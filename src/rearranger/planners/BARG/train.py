"""Train BARG's buffer ranker and residual heuristic.

Example:
    PYTHONPATH=src python -m rearranger.planners.BARG.train \
        --data artifacts/barg/datasets/smoke.pt --output-dir artifacts/barg/checkpoints/smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import (
    BARGDataset,
    BufferTrainingDataset,
    HeuristicTrainingDataset,
    assert_root_split_integrity,
    collate_buffer_samples,
    collate_heuristic_samples,
    load_dataset,
)
from .models import BufferRankNet, HeuristicNet, checkpoint_payload, choose_device


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _scale(values: Sequence[torch.Tensor]) -> float:
    if not values:
        return 1.0
    flat = torch.cat([value.flatten().float() for value in values])
    finite = flat[torch.isfinite(flat)]
    if finite.numel() < 2:
        return max(float(finite.abs().max()) if finite.numel() else 1.0, 1.0)
    # Tiny smoke datasets can contain nearly identical targets; never amplify
    # them by dividing through an almost-zero empirical standard deviation.
    return max(float(finite.std(unbiased=False)), 1.0)


def _ranking_loss(predictions: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    losses = []
    for pred, target, valid in zip(predictions, targets, mask):
        indices = torch.nonzero(valid, as_tuple=False).flatten()
        if indices.numel() < 2:
            continue
        best = indices[target[indices].argmin()]
        worst = indices[target[indices].argmax()]
        if torch.isclose(target[best], target[worst]):
            continue
        losses.append(torch.relu(0.1 - (pred[worst] - pred[best])))
    return torch.stack(losses).mean() if losses else predictions.sum() * 0.0


def _buffer_epoch(model, loader, optimizer, device, target_scale, ranking_weight) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    batches = 0
    for batch in loader:
        spatial = batch["spatial"].to(device)
        valid_mask = batch["valid_mask"].to(device)
        obj_features = batch["object_features"].to(device)
        coords = batch["coords"].to(device)
        label_mask = batch["label_mask"].to(device)
        targets = batch["targets"].to(device) / target_scale
        score_maps = model(spatial, valid_mask, obj_features)
        batch_indices = torch.arange(score_maps.size(0), device=device).unsqueeze(1)
        predictions = score_maps[batch_indices, coords[:, :, 0], coords[:, :, 1]]
        regression = nn.functional.smooth_l1_loss(
            predictions[label_mask], targets[label_mask]
        )
        loss = regression + ranking_weight * _ranking_loss(predictions, targets, label_mask)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total += float(loss.detach().cpu())
        batches += 1
    return total / max(batches, 1)


def _heuristic_epoch(model, loader, optimizer, device, target_scale, ranking_weight) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    batches = 0
    for batch in loader:
        prediction = model(
            batch["object_features"].to(device),
            batch["object_mask"].to(device),
            batch["global_features"].to(device),
        )
        targets = batch["target"].to(device) / target_scale
        loss = nn.functional.smooth_l1_loss(prediction, targets)
        if ranking_weight > 0 and prediction.numel() >= 2:
            order = torch.argsort(batch["value"].to(device))
            low, high = order[0], order[-1]
            if not torch.isclose(targets[low], targets[high]):
                loss = loss + ranking_weight * torch.relu(0.1 - (prediction[high] - prediction[low]))
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total += float(loss.detach().cpu())
        batches += 1
    return total / max(batches, 1)


def train(args: argparse.Namespace) -> Dict[str, Path]:
    _seed_everything(args.seed)
    payload = load_dataset(args.data)
    assert_root_split_integrity(payload)
    train_raw = BARGDataset(payload, split="train")
    if len(train_raw) == 0:
        raise ValueError("Dataset contains no exact or bounded training-split records")
    validation_raw = BARGDataset(payload, split="validation")
    if len(validation_raw) == 0:
        validation_raw = train_raw
        validation_label = "train-fallback"
    else:
        validation_label = "validation"

    buffer_train = BufferTrainingDataset(train_raw)
    buffer_validation = BufferTrainingDataset(validation_raw)
    heuristic_train = HeuristicTrainingDataset(train_raw)
    heuristic_validation = HeuristicTrainingDataset(validation_raw)
    if len(buffer_train) == 0:
        raise ValueError("No exact action Q labels are available for BufferRankNet training")
    if len(heuristic_train) == 0:
        raise ValueError("No exact state values are available for HeuristicNet training")

    generator = torch.Generator().manual_seed(args.seed)
    buffer_train_loader = DataLoader(
        buffer_train,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate_buffer_samples,
    )
    buffer_val_loader = DataLoader(
        buffer_validation,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_buffer_samples,
    )
    heuristic_train_loader = DataLoader(
        heuristic_train,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate_heuristic_samples,
    )
    heuristic_val_loader = DataLoader(
        heuristic_validation,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_heuristic_samples,
    )

    buffer_scale = _scale([buffer_train[index]["targets"] for index in range(len(buffer_train))])
    heuristic_scale = _scale(
        [heuristic_train[index]["target"].view(1) for index in range(len(heuristic_train))]
    )
    device = choose_device(args.device)
    buffer_model = BufferRankNet(hidden_channels=args.buffer_hidden).to(device)
    heuristic_model = HeuristicNet(hidden_dim=args.heuristic_hidden).to(device)
    buffer_optimizer = torch.optim.Adam(buffer_model.parameters(), lr=args.learning_rate)
    heuristic_optimizer = torch.optim.Adam(heuristic_model.parameters(), lr=args.learning_rate)

    metrics = {}
    for epoch in range(1, args.epochs + 1):
        buffer_train_loss = _buffer_epoch(
            buffer_model,
            buffer_train_loader,
            buffer_optimizer,
            device,
            buffer_scale,
            args.ranking_weight,
        )
        heuristic_train_loss = _heuristic_epoch(
            heuristic_model,
            heuristic_train_loader,
            heuristic_optimizer,
            device,
            heuristic_scale,
            args.ranking_weight,
        )
        with torch.no_grad():
            buffer_val_loss = _buffer_epoch(
                buffer_model, buffer_val_loader, None, device, buffer_scale, args.ranking_weight
            )
            heuristic_val_loss = _heuristic_epoch(
                heuristic_model,
                heuristic_val_loader,
                None,
                device,
                heuristic_scale,
                args.ranking_weight,
            )
        metrics = {
            "epoch": epoch,
            "buffer_train_loss": buffer_train_loss,
            "buffer_validation_loss": buffer_val_loss,
            "heuristic_train_loss": heuristic_train_loss,
            "heuristic_validation_loss": heuristic_val_loss,
            "validation_split": validation_label,
        }
        print(
            f"epoch {epoch:03d} buffer={buffer_train_loss:.5f}/{buffer_val_loss:.5f} "
            f"heuristic={heuristic_train_loss:.5f}/{heuristic_val_loss:.5f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    buffer_path = args.output_dir / "buffer_rank.pt"
    heuristic_path = args.output_dir / "heuristic.pt"
    torch.save(
        checkpoint_payload(
            buffer_model,
            "buffer_rank",
            {"target_scale": buffer_scale, "target": "Q regret"},
            args.seed,
            {"loss": metrics["buffer_validation_loss"], "split": validation_label},
        ),
        buffer_path,
    )
    torch.save(
        checkpoint_payload(
            heuristic_model,
            "heuristic",
            {"target_scale": heuristic_scale, "target": "residual above analytical anchor"},
            args.seed,
            {"loss": metrics["heuristic_validation_loss"], "split": validation_label},
        ),
        heuristic_path,
    )
    summary_path = args.output_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "data": str(args.data),
                "device": str(device),
                "seed": args.seed,
                "epochs": args.epochs,
                "buffer_samples": len(buffer_train),
                "heuristic_samples": len(heuristic_train),
                "buffer_target_scale": buffer_scale,
                "heuristic_target_scale": heuristic_scale,
                **metrics,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved checkpoints to {args.output_dir}")
    return {"buffer": buffer_path, "heuristic": heuristic_path, "summary": summary_path}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/barg/checkpoints/smoke"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--ranking-weight", type=float, default=0.1)
    parser.add_argument("--buffer-hidden", type=int, default=16)
    parser.add_argument("--heuristic-hidden", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=17)
    return parser


def main(argv: Optional[Sequence[str]] = None):
    return train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
