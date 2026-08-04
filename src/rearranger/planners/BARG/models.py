from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from rearranger.environment.specs import Indices, OBJECTS
from rearranger.environment.utils import build_parent_of, get_patch_slice


BUFFER_CHANNELS = 8
BUFFER_OBJECT_FEATURES = 9
HEURISTIC_OBJECT_FEATURES = 16
HEURISTIC_GLOBAL_FEATURES = 6


@dataclass(frozen=True)
class BufferRankConfig:
    in_channels: int = BUFFER_CHANNELS
    object_feature_dim: int = BUFFER_OBJECT_FEATURES
    hidden_channels: int = 32


@dataclass(frozen=True)
class HeuristicConfig:
    object_feature_dim: int = HEURISTIC_OBJECT_FEATURES
    global_feature_dim: int = HEURISTIC_GLOBAL_FEATURES
    hidden_dim: int = 64


class BufferRankNet(nn.Module):
    def __init__(
        self,
        in_channels: int = BUFFER_CHANNELS,
        object_feature_dim: int = BUFFER_OBJECT_FEATURES,
        hidden_channels: int = 32,
    ) -> None:
        super().__init__()
        self.config = BufferRankConfig(in_channels, object_feature_dim, hidden_channels)
        h = hidden_channels
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, h, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(h, h, 3, padding=1),
            nn.ReLU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(h, 2 * h, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(2 * h, 2 * h, 3, padding=1),
            nn.ReLU(),
        )
        self.object_encoder = nn.Sequential(
            nn.Linear(object_feature_dim, 2 * h),
            nn.ReLU(),
            nn.Linear(2 * h, 2 * h),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(3 * h, h, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(h, h, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(h, 1, 1),
        )

    def forward(
        self,
        spatial_features: torch.Tensor,
        valid_mask: torch.Tensor,
        object_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if spatial_features.ndim != 4:
            raise ValueError("spatial_features must have shape [B,C,H,W]")
        if valid_mask.ndim == 4 and valid_mask.size(1) == 1:
            valid_mask = valid_mask[:, 0]
        if valid_mask.ndim != 3:
            raise ValueError("valid_mask must have shape [B,H,W] or [B,1,H,W]")

        skip = self.enc1(spatial_features)
        pooled = F.max_pool2d(skip, kernel_size=2, stride=2, ceil_mode=True)
        encoded = self.enc2(pooled)
        if object_features is None:
            object_features = torch.zeros(
                spatial_features.size(0),
                self.config.object_feature_dim,
                device=spatial_features.device,
                dtype=spatial_features.dtype,
            )
        conditioning = self.object_encoder(object_features).unsqueeze(-1).unsqueeze(-1)
        encoded = encoded + conditioning
        up = F.interpolate(encoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        scores = self.decoder(torch.cat([skip, up], dim=1)).squeeze(1)
        return scores.masked_fill(~valid_mask.bool(), float("inf"))


class HeuristicNet(nn.Module):
    def __init__(
        self,
        object_feature_dim: int = HEURISTIC_OBJECT_FEATURES,
        global_feature_dim: int = HEURISTIC_GLOBAL_FEATURES,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.config = HeuristicConfig(object_feature_dim, global_feature_dim, hidden_dim)
        self.object_encoder = nn.Sequential(
            nn.Linear(object_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + global_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        object_features: torch.Tensor,
        object_mask: torch.Tensor,
        global_features: torch.Tensor,
    ) -> torch.Tensor:
        if object_features.ndim != 3:
            raise ValueError("object_features must have shape [B,N,F]")
        mask = object_mask.bool()
        encoded = self.object_encoder(object_features)
        mask_f = mask.unsqueeze(-1).to(encoded.dtype)
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        mean_pool = (encoded * mask_f).sum(dim=1) / denom
        max_pool = encoded.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
        max_pool = torch.where(torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool))
        raw = self.head(torch.cat([mean_pool, max_pool, global_features], dim=-1)).squeeze(-1)
        # The model predicts a non-negative residual above the analytical anchor.
        return F.softplus(raw)


def _draw_object_map(
    state_tensor: torch.Tensor,
    obj: int,
    grid_size: Tuple[int, int],
) -> torch.Tensor:
    result = torch.zeros(grid_size, dtype=torch.float32)
    coord = state_tensor[obj, Indices.COORD].tolist()
    size = state_tensor[obj, Indices.SIZE].tolist()
    result[get_patch_slice(coord, size, grid_size)] = 1.0
    return result


def buffer_features_from_tensors(
    current: torch.Tensor,
    current_table: torch.Tensor,
    target: torch.Tensor,
    target_table: torch.Tensor,
    manipulator: torch.Tensor,
    grid_size: Tuple[int, int],
    obj: int,
    valid_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the eight spatial channels and selected-object feature vector."""

    h, w = grid_size
    rows = torch.linspace(-1.0, 1.0, h).view(h, 1).expand(h, w)
    cols = torch.linspace(-1.0, 1.0, w).view(1, w).expand(h, w)
    manipulator_map = torch.zeros((h, w), dtype=torch.float32)
    mx = int(manipulator[0].clamp(0, h - 1).item())
    my = int(manipulator[1].clamp(0, w - 1).item())
    manipulator_map[mx, my] = 1.0

    spatial = torch.stack(
        [
            (current_table != 0).float(),
            (target_table != 0).float(),
            _draw_object_map(current, obj, grid_size),
            _draw_object_map(target, obj, grid_size),
            manipulator_map,
            valid_mask.float(),
            rows,
            cols,
        ]
    )
    cur = current[obj, Indices.COORD].float()
    tgt = target[obj, Indices.COORD].float()
    scale = torch.tensor([max(h - 1, 1), max(w - 1, 1)], dtype=torch.float32)
    size_scale = torch.tensor([max(h, 1), max(w, 1)], dtype=torch.float32)
    label_scale = max(max(OBJECTS.keys()), 1)
    obj_features = torch.cat(
        [
            current[obj, Indices.LABEL].float() / label_scale,
            current[obj, Indices.SIZE].float() / size_scale,
            cur / scale,
            tgt / scale,
            (tgt - cur) / scale,
        ]
    )
    return spatial, obj_features


def build_buffer_features(env: Any, state: Dict[str, torch.Tensor], obj: int, valid_mask: torch.Tensor):
    return buffer_features_from_tensors(
        current=state["current"],
        current_table=state["table"],
        target=env.target_objects_state,
        target_table=env.target_table,
        manipulator=state["manipulator"],
        grid_size=tuple(env.grid_size),
        obj=obj,
        valid_mask=valid_mask,
    )


def heuristic_features_from_tensors(
    current: torch.Tensor,
    target: torch.Tensor,
    manipulator: torch.Tensor,
    grid_size: Tuple[int, int],
    anchor: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create shared per-object features and global features for HeuristicNet."""

    n = current.size(0)
    h, w = grid_size
    coord_scale = torch.tensor([max(h - 1, 1), max(w - 1, 1)], dtype=torch.float32)
    size_scale = torch.tensor([max(h, 1), max(w, 1)], dtype=torch.float32)
    cur_parent = build_parent_of(current)
    tgt_parent = build_parent_of(target)
    categories = list(dict.fromkeys(value["category"] for value in OBJECTS.values()))
    category_index = {name: index for index, name in enumerate(categories)}
    rows = []
    for obj in range(n):
        label = int(current[obj, Indices.LABEL].item())
        category = torch.zeros(4, dtype=torch.float32)
        category[category_index[OBJECTS[label]["category"]]] = 1.0
        cur = current[obj, Indices.COORD].float()
        tgt = target[obj, Indices.COORD].float()
        satisfied = float(torch.equal(current[obj], target[obj]))
        rows.append(
            torch.cat(
                [
                    torch.tensor([label / max(max(OBJECTS.keys()), 1)], dtype=torch.float32),
                    category,
                    current[obj, Indices.SIZE].float() / size_scale,
                    cur / coord_scale,
                    tgt / coord_scale,
                    (tgt - cur) / coord_scale,
                    torch.tensor([(int(cur_parent[obj]) + 1) / (n + 1)], dtype=torch.float32),
                    torch.tensor([(int(tgt_parent[obj]) + 1) / (n + 1)], dtype=torch.float32),
                    torch.tensor([satisfied], dtype=torch.float32),
                ]
            )
        )
    object_features = torch.stack(rows)
    area = (current[:, Indices.SIZE].float().prod(dim=1).sum() / float(h * w)).item()
    global_features = torch.tensor(
        [
            float(manipulator[0]) / max(h - 1, 1),
            float(manipulator[1]) / max(w - 1, 1),
            n / 10.0,
            area,
            h / max(w, 1),
            anchor / max(n, 1),
        ],
        dtype=torch.float32,
    )
    return object_features, torch.ones(n, dtype=torch.bool), global_features


def build_heuristic_features(env: Any, state: Dict[str, torch.Tensor], anchor: float):
    return heuristic_features_from_tensors(
        state["current"],
        env.target_objects_state,
        state["manipulator"],
        tuple(env.grid_size),
        anchor,
    )


def checkpoint_payload(
    model: nn.Module,
    model_type: str,
    normalization: Dict[str, float],
    seed: int,
    validation_metrics: Dict[str, float],
) -> Dict[str, Any]:
    config = asdict(model.config) if hasattr(model, "config") else {}
    return {
        "format_version": 1,
        "model_type": model_type,
        "architecture": config,
        "normalization": normalization,
        "model_state": model.state_dict(),
        "seed": int(seed),
        "validation_metrics": validation_metrics,
    }


def load_model_checkpoint(path: str | Path, device: torch.device):
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    model_type = checkpoint.get("model_type")
    architecture = checkpoint.get("architecture", {})
    if model_type == "buffer_rank":
        model = BufferRankNet(**architecture)
    elif model_type == "heuristic":
        model = HeuristicNet(**architecture)
    else:
        raise ValueError(f"Unsupported BARG checkpoint model_type: {model_type!r}")
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

