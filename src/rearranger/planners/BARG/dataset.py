from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .models import buffer_features_from_tensors, heuristic_features_from_tensors


DATASET_FORMAT_VERSION = 1


def save_dataset(
    path: str | Path,
    records: Sequence[Dict[str, Any]],
    problems: Sequence[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": DATASET_FORMAT_VERSION,
        "metadata": dict(metadata or {}),
        "problems": list(problems),
        "records": list(records),
    }
    torch.save(payload, path)
    return path


def load_dataset(path: str | Path) -> Dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format_version") != DATASET_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported BARG dataset format {payload.get('format_version')!r}; "
            f"expected {DATASET_FORMAT_VERSION}."
        )
    if "records" not in payload or "problems" not in payload:
        raise ValueError("Malformed BARG dataset: missing records or problems")
    return payload


class BARGDataset(Dataset):
    """Raw state-record dataset, optionally filtered by root-problem split."""

    def __init__(self, source: str | Path | Dict[str, Any], split: Optional[str] = None):
        self.payload = load_dataset(source) if isinstance(source, (str, Path)) else source
        records = self.payload["records"]
        if split is not None:
            records = [record for record in records if record.get("split") == split]
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.records[index]


class BufferTrainingDataset(Dataset):
    """One item per state/object pair with sparse exact Q labels."""

    def __init__(self, raw: BARGDataset):
        self.items: List[Tuple[int, int, torch.Tensor]] = []
        self.raw = raw
        for record_index, record in enumerate(raw.records):
            objects = record["action_objects"].long()
            exact = record["q_exact"].bool()
            for obj in torch.unique(objects[exact]).tolist():
                action_indices = torch.nonzero((objects == obj) & exact, as_tuple=False).flatten()
                if action_indices.numel() > 0:
                    self.items.append((record_index, int(obj), action_indices))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        record_index, obj, indices = self.items[index]
        record = self.raw.records[record_index]
        grid_size = tuple(record["grid_size"])
        valid_mask = torch.zeros(grid_size, dtype=torch.bool)
        all_obj_coords = record["buffer_coords"][record["action_objects"] == obj]
        valid_mask[all_obj_coords[:, 0], all_obj_coords[:, 1]] = True
        spatial, object_features = buffer_features_from_tensors(
            record["state"]["current"],
            record["state"]["table"],
            record["target"],
            record["target_table"],
            record["state"]["manipulator"],
            grid_size,
            obj,
            valid_mask,
        )
        q_values = record["q_values"][indices].float()
        regrets = q_values - q_values.min()
        return {
            "spatial": spatial,
            "object_features": object_features,
            "valid_mask": valid_mask,
            "coords": record["buffer_coords"][indices].long(),
            "targets": regrets,
        }


def collate_buffer_samples(samples: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("Cannot collate an empty buffer batch")
    max_labels = max(sample["coords"].size(0) for sample in samples)
    coords = torch.zeros((len(samples), max_labels, 2), dtype=torch.long)
    targets = torch.zeros((len(samples), max_labels), dtype=torch.float32)
    label_mask = torch.zeros((len(samples), max_labels), dtype=torch.bool)
    for index, sample in enumerate(samples):
        count = sample["coords"].size(0)
        coords[index, :count] = sample["coords"]
        targets[index, :count] = sample["targets"]
        label_mask[index, :count] = True
    return {
        "spatial": torch.stack([sample["spatial"] for sample in samples]),
        "object_features": torch.stack([sample["object_features"] for sample in samples]),
        "valid_mask": torch.stack([sample["valid_mask"] for sample in samples]),
        "coords": coords,
        "targets": targets,
        "label_mask": label_mask,
    }


class HeuristicTrainingDataset(Dataset):
    """Exact teacher states for residual cost-to-go supervision."""

    def __init__(self, raw: BARGDataset):
        self.records = [record for record in raw.records if bool(record["exact"])]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        record = self.records[index]
        anchor = float(record["anchor"])
        object_features, object_mask, global_features = heuristic_features_from_tensors(
            record["state"]["current"],
            record["target"],
            record["state"]["manipulator"],
            tuple(record["grid_size"]),
            anchor,
        )
        residual = max(float(record["value"]) - anchor, 0.0)
        return {
            "object_features": object_features,
            "object_mask": object_mask,
            "global_features": global_features,
            "target": torch.tensor(residual, dtype=torch.float32),
            "value": torch.tensor(float(record["value"]), dtype=torch.float32),
        }


def collate_heuristic_samples(samples: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("Cannot collate an empty heuristic batch")
    batch_size = len(samples)
    max_objects = max(sample["object_features"].size(0) for sample in samples)
    feature_dim = samples[0]["object_features"].size(1)
    objects = torch.zeros((batch_size, max_objects, feature_dim), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_objects), dtype=torch.bool)
    for index, sample in enumerate(samples):
        count = sample["object_features"].size(0)
        objects[index, :count] = sample["object_features"]
        mask[index, :count] = sample["object_mask"]
    return {
        "object_features": objects,
        "object_mask": mask,
        "global_features": torch.stack([sample["global_features"] for sample in samples]),
        "target": torch.stack([sample["target"] for sample in samples]),
        "value": torch.stack([sample["value"] for sample in samples]),
    }


def assert_root_split_integrity(payload: Dict[str, Any]) -> None:
    """Raise when one root problem appears in more than one split."""
    splits: Dict[str, set[str]] = defaultdict(set)
    for record in payload["records"]:
        splits[record["problem_id"]].add(record["split"])
    leaking = {problem_id: values for problem_id, values in splits.items() if len(values) > 1}
    if leaking:
        raise ValueError(f"Root-problem split leakage detected: {leaking}")
