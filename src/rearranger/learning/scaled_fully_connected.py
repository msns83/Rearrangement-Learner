import math
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split


# ---------------------- Device ----------------------
def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------- Scene Processing ----------------------
def parse_raw_scene(raw: torch.Tensor):
    """
    raw: [O, O+5]
      col0: object id (int 0..12)
      col1: width
      col2: height
      col3: x (0..100)
      col4: y (0..100)
      col5..: one-hot (length O) stack target
    Returns:
      obj_ids: [O] int64
      stack_ids: [O] int64 (0 = none, else 1..O)
      cont: [O,4] float32  (width*, height*, x*, y*)
    """
    raw = raw.to(torch.float32)
    O = raw.shape[0]
    one_hot = raw[:, 5:]
    stack_idx = one_hot.argmax(dim=1) + 1
    stack_idx[one_hot.sum(dim=1) == 0] = 0  # 0 = no stack parent
    obj_ids = raw[:, 0].to(torch.long)
    cont = torch.stack([
        raw[:, 1] * 0.1,   # width
        raw[:, 2] * 0.1,   # height
        raw[:, 3] * 0.01,  # x
        raw[:, 4] * 0.01,  # y
    ], dim=1)
    return obj_ids, stack_idx.to(torch.long), cont


# ---------------------- Dataset ----------------------
class UltraLearningData(Dataset):
    def __init__(self, data_path, cost_normalize=True):
        blob = torch.load(data_path)
        cur_ids, cur_stack, cur_cont = [], [], []
        tgt_ids, tgt_stack, tgt_cont = [], [], []
        costs = []

        for item in blob:
            current_raw, target_raw, cost_val, _ = item
            current_raw = torch.as_tensor(current_raw)
            target_raw = torch.as_tensor(target_raw)
            o1, s1, c1 = parse_raw_scene(current_raw)
            o2, s2, c2 = parse_raw_scene(target_raw)
            cur_ids.append(o1)
            cur_stack.append(s1)
            cur_cont.append(c1)
            tgt_ids.append(o2)
            tgt_stack.append(s2)
            tgt_cont.append(c2)
            costs.append(float(torch.as_tensor(cost_val).item()))

        self.cur_ids = torch.stack(cur_ids)        # [N,O]
        self.cur_stack = torch.stack(cur_stack)    # [N,O]
        self.cur_cont = torch.stack(cur_cont)      # [N,O,4]
        self.tgt_ids = torch.stack(tgt_ids)
        self.tgt_stack = torch.stack(tgt_stack)
        self.tgt_cont = torch.stack(tgt_cont)
        self.cost = torch.tensor(costs, dtype=torch.float32)  # [N]

        self.cost_normalize = cost_normalize
        if cost_normalize:
            self.cost_mean = self.cost.mean()
            self.cost_std = self.cost.std().clamp_min(1e-6)
            self.norm_cost = (self.cost - self.cost_mean) / self.cost_std
        else:
            self.cost_mean = None
            self.cost_std = None
            self.norm_cost = self.cost

    def __len__(self):
        return self.cost.shape[0]

    def __getitem__(self, idx):
        return (
            self.cur_ids[idx],
            self.cur_stack[idx],
            self.cur_cont[idx],
            self.tgt_ids[idx],
            self.tgt_stack[idx],
            self.tgt_cont[idx],
            self.norm_cost[idx],
        )


# ---------------------- Model ----------------------
class UltraCostNet(nn.Module):
    def __init__(
        self,
        num_objects,
        object_id_vocab=13,
        obj_id_emb_dim=16,
        stack_emb_dim=8,
        cont_dim=4,
        obj_hidden=64,
        fusion_hidden=64,
        scene_hidden=(128, 64),
        dropout=0.1,
    ):
        super().__init__()
        self.num_objects = num_objects

        # Embeddings
        self.obj_id_emb = nn.Embedding(object_id_vocab, obj_id_emb_dim)
        self.stack_emb = nn.Embedding(num_objects + 1, stack_emb_dim)  # index 0 = none

        per_obj_in = obj_id_emb_dim + stack_emb_dim + cont_dim
        self.obj_encoder = nn.Sequential(
            nn.Linear(per_obj_in, obj_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(obj_hidden, obj_hidden),
            nn.SiLU(),
        )

        # Fusion of current/target per object:
        # concat(cur_feat, tgt_feat, diff_feat, abs_diff_feat, delta_cont)
        fusion_in = obj_hidden * 4 + cont_dim
        self.fusion_encoder = nn.Sequential(
            nn.Linear(fusion_in, fusion_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, fusion_hidden),
            nn.SiLU(),
        )

        scene_pair_in = fusion_hidden * 2  # mean + max pool
        # Add difference features at scene level (optional)
        # We keep it simple: final MLP
        mlp_layers = []
        last = scene_pair_in
        for h in scene_hidden:
            mlp_layers += [nn.Linear(last, h), nn.SiLU(), nn.Dropout(dropout)]
            last = h
        mlp_layers.append(nn.Linear(last, 1))
        self.head = nn.Sequential(*mlp_layers)

    def forward(
        self,
        cur_ids, cur_stack, cur_cont,
        tgt_ids, tgt_stack, tgt_cont
    ):
        # Shapes:
        # ids, stack: [B,O]
        # cont: [B,O,4]
        if cur_ids.dim() == 2:  # assume batched
            pass
        else:
            raise ValueError("Inputs must be batched: [B,O] / [B,O,4]")

        B, O = cur_ids.shape

        # Embeddings
        cur_feat = torch.cat([
            self.obj_id_emb(cur_ids),
            self.stack_emb(cur_stack),
            cur_cont
        ], dim=-1)
        tgt_feat = torch.cat([
            self.obj_id_emb(tgt_ids),
            self.stack_emb(tgt_stack),
            tgt_cont
        ], dim=-1)

        cur_enc = self.obj_encoder(cur_feat)  # [B,O,H]
        tgt_enc = self.obj_encoder(tgt_feat)  # [B,O,H]

        diff_enc = tgt_enc - cur_enc
        abs_diff_enc = diff_enc.abs()
        delta_cont = tgt_cont - cur_cont  # [B,O,4]

        fused = torch.cat([cur_enc, tgt_enc, diff_enc, abs_diff_enc, delta_cont], dim=-1)
        fused_obj = self.fusion_encoder(fused)  # [B,O,Fh]

        # Pool
        mean_pool = fused_obj.mean(dim=1)
        max_pool, _ = fused_obj.max(dim=1)
        scene_pair = torch.cat([mean_pool, max_pool], dim=-1)  # [B, 2*Fh]

        out = self.head(scene_pair).squeeze(-1)
        return out


# ---------------------- Trainer ----------------------
class UltraCostTrainer:
    def __init__(self,
                 model_name,
                 num_objects,
                 batch_size=256,
                 lr=1e-3,
                 weight_decay=1e-4,
                 dropout=0.1,
                 patience=15,
                 grad_clip=1.0,
                 cost_normalize=True):
        self.model_name = model_name
        self.num_objects = num_objects
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.patience = patience
        self.grad_clip = grad_clip
        self.cost_normalize = cost_normalize

        self.device = select_device()
        self._set_seed()
        self.model = UltraCostNet(
            num_objects=num_objects,
            dropout=dropout
        ).to(self.device)

        self.optim = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optim, mode='min', factor=0.5, patience=5
        )
        self.crit = nn.SmoothL1Loss()  # Huber
        self.history = {"train_mae": [], "val_mae": [], "val_rmse": []}
        print(f"selected device for model: {self.device}")

    def load_data(self, data_path, dataset_cls=UltraLearningData,
                  val_split=0.2, test_split=0.1):
        full_ds = dataset_cls(data_path, cost_normalize=self.cost_normalize)
        N = len(full_ds)
        val_n = int(N * val_split)
        test_n = int(N * test_split)
        train_n = N - val_n - test_n
        if train_n <= 0:
            raise ValueError("Not enough data for splits.")
        train_ds, val_ds, test_ds = random_split(
            full_ds, [train_n, val_n, test_n],
            generator=torch.Generator().manual_seed(42)
        )
        pin = (self.device.type == "cuda")
        self.train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True,
                                       pin_memory=pin)
        self.val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False,
                                     pin_memory=pin)
        self.test_loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False,
                                      pin_memory=pin)
        self.cost_mean = full_ds.cost_mean
        self.cost_std = full_ds.cost_std
        print("Data loaded. Normalization:", "ON" if self.cost_normalize else "OFF")

    def train(self, epochs=200):
        best_val = float("inf")
        bad = 0
        save_path = f"./{self.model_name}.pt"

        for epoch in range(1, epochs + 1):
            train_mae = self._train_one_epoch()
            val_mae, val_rmse = self._evaluate(self.val_loader)
            self.history["train_mae"].append(train_mae)
            self.history["val_mae"].append(val_mae)
            self.history["val_rmse"].append(val_rmse)

            self.scheduler.step(val_mae)

            print(f"Epoch {epoch:03d}: train_MAE={train_mae:.4f} | "
                  f"val_MAE={val_mae:.4f} | val_RMSE={val_rmse:.4f} | lr={self.optim.param_groups[0]['lr']:.2e}")

            if val_mae < best_val - 1e-5:
                best_val = val_mae
                bad = 0
                torch.save({
                    "model_state": self.model.state_dict(),
                    "num_objects": self.num_objects,
                    "cost_normalize": self.cost_normalize,
                    "cost_mean": (self.cost_mean.item()
                                  if self.cost_mean is not None else None),
                    "cost_std": (self.cost_std.item()
                                 if self.cost_std is not None else None),
                }, save_path)
            else:
                bad += 1
                if bad >= self.patience:
                    print("Early stopping.")
                    break

        print(f"Best Val MAE: {best_val:.4f}")
        ckpt = torch.load(save_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        test_mae, test_rmse = self._evaluate(self.test_loader)
        print(f"Test: MAE={test_mae:.4f} | RMSE={test_rmse:.4f}")
        print(f"Saved to {save_path}")

    def _train_one_epoch(self):
        self.model.train()
        mae_sum = 0.0
        n = 0
        for batch in self.train_loader:
            (cid, cs, cc, tid, ts, tc, y) = batch
            cid = cid.to(self.device)
            cs = cs.to(self.device)
            cc = cc.to(self.device)
            tid = tid.to(self.device)
            ts = ts.to(self.device)
            tc = tc.to(self.device)
            y = y.to(self.device)

            self.optim.zero_grad(set_to_none=True)
            pred = self.model(cid, cs, cc, tid, ts, tc)
            loss = self.crit(pred, y)
            loss.backward()
            if self.grad_clip:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optim.step()

            with torch.no_grad():
                d = (pred - y).abs()
                mae_sum += d.sum().item()
                n += y.numel()

        return mae_sum / max(1, n)

    @torch.no_grad()
    def _evaluate(self, loader):
        self.model.eval()
        mae = 0.0
        mse = 0.0
        n = 0
        for batch in loader:
            (cid, cs, cc, tid, ts, tc, y) = batch
            cid = cid.to(self.device)
            cs = cs.to(self.device)
            cc = cc.to(self.device)
            tid = tid.to(self.device)
            ts = ts.to(self.device)
            tc = tc.to(self.device)
            y = y.to(self.device)
            pred = self.model(cid, cs, cc, tid, ts, tc)
            diff = pred - y
            mae += diff.abs().sum().item()
            mse += (diff * diff).sum().item()
            n += y.numel()
        mae /= max(1, n)
        rmse = math.sqrt(mse / max(1, n))

        # If cost normalized, convert MAE back to original scale for reporting
        if self.cost_normalize and self.cost_std is not None:
            mae *= self.cost_std.item()
            rmse *= self.cost_std.item()
        return mae, rmse

    def _set_seed(self, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ---------------------- Inference Wrapper ----------------------
class UltraCostEstimator:
    def __init__(self, ckpt_path):
        self.device = select_device()
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.num_objects = ckpt["num_objects"]
        self.cost_normalize = ckpt.get("cost_normalize", False)
        self.cost_mean = ckpt.get("cost_mean", None)
        self.cost_std = ckpt.get("cost_std", None)
        if self.cost_mean is not None:
            self.cost_mean = torch.tensor(self.cost_mean, device=self.device)
        if self.cost_std is not None:
            self.cost_std = torch.tensor(self.cost_std, device=self.device)

        self.model = UltraCostNet(num_objects=self.num_objects).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @torch.no_grad()
    def __call__(self, current_scene_raw, target_scene_raw):
        cur = torch.as_tensor(current_scene_raw)
        tgt = torch.as_tensor(target_scene_raw)

        if cur.dim() == 2:  # single
            cid, cs, cc = parse_raw_scene(cur)
            tid, ts, tc = parse_raw_scene(tgt)
            cid = cid.unsqueeze(0)
            cs = cs.unsqueeze(0)
            cc = cc.unsqueeze(0)
            tid = tid.unsqueeze(0)
            ts = ts.unsqueeze(0)
            tc = tc.unsqueeze(0)
        elif cur.dim() == 3:
            # batch dimension
            cid_list, cs_list, cc_list = [], [], []
            tid_list, ts_list, tc_list = [], [], []
            for i in range(cur.shape[0]):
                a, b, c = parse_raw_scene(cur[i])
                d, e, f = parse_raw_scene(tgt[i])
                cid_list.append(a)
                cs_list.append(b)
                cc_list.append(c)
                tid_list.append(d)
                ts_list.append(e)
                tc_list.append(f)
            cid = torch.stack(cid_list)
            cs = torch.stack(cs_list)
            cc = torch.stack(cc_list)
            tid = torch.stack(tid_list)
            ts = torch.stack(ts_list)
            tc = torch.stack(tc_list)

        cid = cid.to(self.device)
        cs = cs.to(self.device)
        cc = cc.to(self.device)
        tid = tid.to(self.device)
        ts = ts.to(self.device)
        tc = tc.to(self.device)

        pred_norm = self.model(cid, cs, cc, tid, ts, tc)

        if self.cost_normalize and (self.cost_mean is not None) and (self.cost_std is not None):
            pred = pred_norm * self.cost_std + self.cost_mean
        else:
            pred = pred_norm

        if pred.numel() == 1:
            return pred.item()
        return pred.cpu()