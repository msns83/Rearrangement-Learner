"""Neural heuristic model and checkpoint helpers for MAJ."""

from __future__ import annotations

from pathlib import Path

import torch

from rearranger.planners.BARG.models import (
    HEURISTIC_GLOBAL_FEATURES,
    HEURISTIC_OBJECT_FEATURES,
    HeuristicNet,
    build_heuristic_features,
    checkpoint_payload,
    choose_device,
)


class MAJHeuristicNet(HeuristicNet):
    """Permutation-insensitive predictor of residual cost-to-go.

    It shares one MLP across all objects, then uses mean and max pooling.  The
    output is a non-negative residual above the simple analytical estimate.
    MAJ uses this value only to order its bounded search.
    """


def load_maj_checkpoint(path: str | Path, device: torch.device):
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if payload.get("model_type") != "maj_heuristic":
        raise ValueError(
            f"Checkpoint {path} has model_type={payload.get('model_type')!r}; "
            "expected 'maj_heuristic'."
        )
    model = MAJHeuristicNet(**payload.get("architecture", {}))
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, payload


__all__ = [
    "MAJHeuristicNet",
    "build_heuristic_features",
    "checkpoint_payload",
    "choose_device",
    "load_maj_checkpoint",
    "HEURISTIC_OBJECT_FEATURES",
    "HEURISTIC_GLOBAL_FEATURES",
]
