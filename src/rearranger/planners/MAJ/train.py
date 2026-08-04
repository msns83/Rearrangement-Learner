"""Train MAJ's neural residual cost-to-go heuristic.

The input is the exact/bounded teacher dataset produced by either
``rearranger.planners.MAJ.data_generation`` or BARG's equivalent command.
Only states whose value was proven exact are used as regression targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from rearranger.planners.BARG.dataset import (
    BARGDataset,
    HeuristicTrainingDataset,
    assert_root_split_integrity,
    collate_heuristic_samples,
    load_dataset,
)

from .models import MAJHeuristicNet, checkpoint_payload, choose_device


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _target_scale(dataset: HeuristicTrainingDataset) -> float:
    targets = torch.stack([dataset[index]["target"] for index in range(len(dataset))]).float()
    return max(float(targets.std(unbiased=False)), 1.0)


def _epoch(model, loader, optimizer, device, scale: float, ranking_weight: float) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    count = 0
    for batch in loader:
        prediction = model(
            batch["object_features"].to(device),
            batch["object_mask"].to(device),
            batch["global_features"].to(device),
        )
        target = batch["target"].to(device) / scale
        loss = torch.nn.functional.smooth_l1_loss(prediction, target)
        if ranking_weight > 0 and prediction.numel() > 1:
            values = batch["value"].to(device)
            low = torch.argmin(values)
            high = torch.argmax(values)
            if not torch.isclose(values[low], values[high]):
                loss = loss + ranking_weight * torch.relu(
                    torch.tensor(0.1, device=device) - (prediction[high] - prediction[low])
                )
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total += float(loss.detach().cpu())
        count += 1
    return total / max(count, 1)


def train(args: argparse.Namespace) -> Dict[str, Path]:
    _seed_everything(args.seed)
    payload = load_dataset(args.data)
    assert_root_split_integrity(payload)
    train_raw = BARGDataset(payload, split="train")
    validation_raw = BARGDataset(payload, split="validation")
    if len(train_raw) == 0:
        raise ValueError("Dataset has no training-split records")
    if len(validation_raw) == 0:
        validation_raw = train_raw
        validation_name = "train-fallback"
    else:
        validation_name = "validation"

    train_dataset = HeuristicTrainingDataset(train_raw)
    validation_dataset = HeuristicTrainingDataset(validation_raw)
    if len(train_dataset) == 0:
        raise ValueError("Dataset has no exact state values for MAJ training")
    if len(validation_dataset) == 0:
        validation_dataset = train_dataset
        validation_name = "train-fallback"

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate_heuristic_samples,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_heuristic_samples,
    )
    scale = _target_scale(train_dataset)
    device = choose_device(args.device)
    model = MAJHeuristicNet(hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    metrics: Dict[str, float] = {}
    for epoch in range(1, args.epochs + 1):
        train_loss = _epoch(
            model, train_loader, optimizer, device, scale, args.ranking_weight
        )
        with torch.no_grad():
            validation_loss = _epoch(
                model, validation_loader, None, device, scale, args.ranking_weight
            )
        metrics = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        }
        print(
            f"epoch {epoch:03d} MAJ heuristic="
            f"{train_loss:.5f}/{validation_loss:.5f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "maj_heuristic.pt"
    torch.save(
        checkpoint_payload(
            model,
            "maj_heuristic",
            {"target_scale": scale, "target": "residual above analytical anchor"},
            args.seed,
            {"loss": metrics["validation_loss"], "split": validation_name},
        ),
        checkpoint_path,
    )
    summary_path = args.output_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "data": str(args.data),
                "device": str(device),
                "seed": args.seed,
                "exact_training_states": len(train_dataset),
                "exact_validation_states": len(validation_dataset),
                "target_scale": scale,
                "validation_split": validation_name,
                **metrics,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved MAJ checkpoint to {checkpoint_path}")
    return {"checkpoint": checkpoint_path, "summary": summary_path}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/maj/checkpoints/smoke")
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--ranking-weight", type=float, default=0.1)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=31)
    return parser


def main(argv: Optional[Sequence[str]] = None):
    return train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()

