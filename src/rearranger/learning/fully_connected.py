import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import random
import math
import torch
import torch.nn as nn


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CostNet(nn.Module):
    def __init__(self, num_objects, feat_per_obj, hidden_sizes=(256, 256, 128, 64), dropout=0.1):
        super().__init__()
        self.num_objects = num_objects
        self.feat_per_obj = feat_per_obj

        in_dim = num_objects * feat_per_obj * 2
        last = in_dim
        layers = []

        for h in hidden_sizes:
            layers += [nn.Linear(last, h), nn.SiLU(), nn.Dropout(dropout)]
            last = h

        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, current_scene, target_scene):
        # Accept [O, F] or [B, O, F]
        if current_scene.dim() == 2 and target_scene.dim() == 2:
            current_scene = current_scene.unsqueeze(0)  # [1, O, F]
            target_scene = target_scene.unsqueeze(0)    # [1, O, F]
        elif not (current_scene.dim() == 3 and target_scene.dim() == 3):
            raise ValueError("Inputs must be [O, F] or [B, O, F].")

        if current_scene.shape[-2:] != (self.num_objects, self.feat_per_obj) or \
           target_scene.shape[-2:] != (self.num_objects, self.feat_per_obj):
            raise ValueError(
                f"Expected per-scene shape (*, {self.num_objects}, {self.feat_per_obj}), "
                f"Got {current_scene.shape} and {target_scene.shape}."
            )

        cur = current_scene.float()
        tgt = target_scene.float()
        # [B, O, 2F]
        x = torch.cat([cur, tgt], dim=-1)
        # [B, O*2F]
        x = x.view(x.size(0), -1)
        out = self.net(x)         # [B, 1]
        return out.squeeze(-1)    # [B]


class Learning_Data(Dataset):
    def __init__(self, data_path):
        blob = torch.load(data_path)

        cur_list = []
        tgt_list = []
        cost_list = []

        for item in blob:
            cur_i, tgt_i, cost_i, _ = item
            cur_list.append(torch.as_tensor(cur_i))
            tgt_list.append(torch.as_tensor(tgt_i))
            cost_list.append(float(torch.as_tensor(cost_i).item()))

        
        self.current = torch.stack([t.to(torch.float32) for t in cur_list], dim=0) # [N, rows, columns]
        self.target = torch.stack([t.to(torch.float32) for t in tgt_list], dim=0) # [N, rows, columns]
        self.cost = torch.tensor(cost_list, dtype=torch.float32) # [N]

        self.mean = None
        self.std = None
        self._normalization()

    def _normalization(self):
        cur = self.current
        tgt = self.target

        # [N, 2, rows, columns]
        cat = torch.stack([cur, tgt], dim=1)

        mu = []
        sd = []

        for c in range(0, int(cur.shape[2])):
            vals = cat[..., c].reshape(-1)
            m = vals.mean()
            s = vals.std(unbiased=False).clamp_min(1e-6)
            mu.append(m)
            sd.append(s)
            self.current[..., c] = (self.current[..., c] - m) / s
            self.target[..., c] = (self.target[..., c] - m) / s

        self.mean = torch.stack(mu)
        self.std = torch.stack(sd)

    def __len__(self):
        return self.cost.shape[0]

    def __getitem__(self, idx):
        return self.current[idx], self.target[idx], self.cost[idx]


class Cost_Trainer():
    def __init__(self, model_name, object_num, feature_num):
        self.model_name = model_name
        self.obj_num = object_num
        self.fea_num = feature_num

        self.patience = 200
        learning_rate = 1e-3
        weight_decay_val = 1e-4
        hidden_layer_prop = (256, 256, 128, 64)
        dropout_val = 0.1
        self.batch_size = 256
        self.val_split = 0.2
        self.test_split = 0.1

        self._set_seed()
        self.device = select_device()

        self.use_amp = (self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)
        self.model = CostNet(
            num_objects=self.obj_num,
            feat_per_obj=self.fea_num,
            hidden_sizes=hidden_layer_prop,
            dropout=dropout_val
        ).to(self.device)

        self.optim = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay_val
        )

        print(f"selected device for network: {self.device}")

    def load_data(self, data_path, data_preprator=Learning_Data):
        dataset = data_preprator(data_path)
        self.mean = dataset.mean
        self.std = dataset.std
        self.train_loader, self.val_loader, self.test_loader = self._create_loaders(
            dataset,
            batch_size=self.batch_size,
            val_split=self.val_split,
            test_split=self.test_split
        )
        print("data loaded succesfully")

    def train(self, epochs=100):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optim, T_max=epochs)

        save_path = "./" + str(self.model_name) + ".pt"

        self.train_mae_hist = []
        self.val_mae_hist = []
        self.val_rmse_hist = []

        best_val = float("inf")
        bad = 0
        to_save = {}

        for epoch in range(1, epochs+1):
            train_mae = self._train_one_epoch(self.train_loader)
            val_mae, val_rmse = self._eval_epoch(self.val_loader)

            self.train_mae_hist.append(train_mae)
            self.val_mae_hist.append(val_mae)
            self.val_rmse_hist.append(val_rmse)

            scheduler.step()

            print(
                f"Epoch {epoch:03d}: train_MAE={train_mae:.4f} | val_MAE={val_mae:.4f} | val_RMSE={val_rmse:.4f}")

            if val_mae < best_val - 1e-5:
                best_val = val_mae
                bad = 0
                to_save = {
                    "model_state": self.model.state_dict(),
                    "cont_mean": self.mean,
                    "cont_std": self.std,
                    "num_objects": self.obj_num,
                    "feat_per_obj": self.fea_num,
                }
            else:
                bad += 1
                if bad >= self.patience:
                    print("early stopping")
                    break

        print(f"Best monitored MAE: {best_val:.4f}")

        ckpt = to_save
        self.model.load_state_dict(ckpt["model_state"])

        val_mae, val_rmse = self._eval_epoch(self.val_loader)
        print(f"Final Val: MAE={val_mae:.4f} | RMSE={val_rmse:.4f}")

        test_mae, test_rmse = self._eval_epoch(self.test_loader)
        print(f"Test: MAE={test_mae:.4f} | RMSE={test_rmse:.4f}")

        torch.save(to_save, save_path)
        print(f"Saved to {save_path}")

    def draw_plots(self):
        plt.figure(figsize=(8, 5))
        plt.plot(self.train_mae_hist, label="Train MAE")
        plt.plot(self.val_mae_hist, label="Validation MAE")
        plt.xlabel("Epoch")
        plt.ylabel("MAE")
        plt.title("Training and Validation MAE")
        plt.legend()
        plt.grid(True)
        plt.show()

        plt.figure(figsize=(8, 5))
        plt.plot(self.val_rmse_hist, label="Validation RMSE", color="red")
        plt.xlabel("Epoch")
        plt.ylabel("RMSE")
        plt.title("Validation RMSE over Epochs")
        plt.legend()
        plt.grid(True)
        plt.show()

    def _set_seed(self, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def _train_one_epoch(self, loader):
        self.model.train()
        total_loss = 0.0
        crit = torch.nn.L1Loss()

        for cur, tgt, y in loader:
            cur = cur.to(self.device)
            tgt = tgt.to(self.device)
            y = y.to(self.device)

            self.optim.zero_grad(set_to_none=True)

            if self.use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    pred = self.model(cur, tgt)
                    loss = crit(pred, y)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optim)
                self.scaler.update()
            else:
                pred = self.model(cur, tgt)
                loss = crit(pred, y)
                loss.backward()
                self.optim.step()

            total_loss += loss.item() * cur.size(0)

        return total_loss / len(loader.dataset)

    def _create_loaders(self, dataset, batch_size, val_split, test_split):
        n = len(dataset)
        val_n = int(n * val_split)
        test_n = int(n * test_split)
        train_n = n - val_n - test_n
        if train_n <= 0:
            raise ValueError(
                "Not enough samples for the requested val/test splits")

        splits = [train_n, val_n, test_n]
        train_ds, val_ds, test_ds = random_split(
            dataset, splits, generator=torch.Generator().manual_seed(42))

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        return train_loader, val_loader, test_loader

    @torch.no_grad()
    def _eval_epoch(self, loader):
        self.model.eval()
        mae = 0.0
        mse = 0.0
        n = 0
        for cur, tgt, y in loader:
            cur = cur.to(self.device)
            tgt = tgt.to(self.device)
            y = y.to(self.device)
            pred = self.model(cur, tgt)
            d = y - pred
            mae += torch.abs(d).sum().item()
            mse += (d ** 2).sum().item()
            n += y.numel()
        mae = mae / max(1, n)
        rmse = math.sqrt(mse / max(1, n))
        return mae, rmse


class Cost_Estimator:
    def __init__(self, ckpt_path):
        self.device = select_device()
        ckpt = torch.load(ckpt_path, map_location=self.device)

        num_objects = ckpt["num_objects"]
        feat_per_obj = ckpt["feat_per_obj"]

        self.model = CostNet(num_objects=num_objects,
                             feat_per_obj=feat_per_obj).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.mean = ckpt["cont_mean"].to(self.device)
        self.std = ckpt["cont_std"].to(self.device)

    @torch.no_grad()
    def __call__(self, current_scene, target_scene):
        cur = torch.as_tensor(current_scene)
        tgt = torch.as_tensor(target_scene)

        cur = cur.to(self.device, dtype=torch.float32).clone()
        tgt = tgt.to(self.device, dtype=torch.float32).clone()

        # Normalize along the last feature dimension
        for c in range(int(cur.shape[-1])):
            cur[..., c] = (cur[..., c] - self.mean[c]) / self.std[c]
            tgt[..., c] = (tgt[..., c] - self.mean[c]) / self.std[c]

        preds = self.model(cur, tgt)
        return preds.item()
