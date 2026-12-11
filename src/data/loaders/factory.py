from __future__ import annotations

from typing import Any

import torch

from src.data.datasets import build_dataset
from src.data.loaders.phase1_dataset import Phase1Dataset, collate_phase1_batch
from src.data.loaders.phase2_dataset import Phase2Dataset, collate_phase2_batch


def build_records(dataset_config: dict[str, Any], split: str, limit: int | None = None):
    return build_dataset(dataset_config).iter_split(split, limit=limit)


def build_phase1_loader(
    dataset_config: dict[str, Any],
    split: str,
    batch_size: int = 1,
    shuffle: bool | None = None,
    num_workers: int = 0,
    augmentation: dict | None = None,
    patch_size: int | None = None,
    patch_mode: str = "random",
    limit: int | None = None,
) -> torch.utils.data.DataLoader:
    is_training = split == "train"
    records = build_records(dataset_config, split, limit=limit)
    dataset = Phase1Dataset(records, augmentation=augmentation, is_training=is_training, patch_size=patch_size, patch_mode=patch_mode)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_training if shuffle is None else shuffle,
        num_workers=num_workers,
        collate_fn=collate_phase1_batch,
    )


def build_phase2_loader(
    dataset_config: dict[str, Any],
    split: str,
    scale: int = 4,
    batch_size: int = 1,
    shuffle: bool | None = None,
    num_workers: int = 0,
    augmentation: dict | None = None,
    patch_size: int | None = None,
    patch_mode: str = "random",
    limit: int | None = None,
) -> torch.utils.data.DataLoader:
    is_training = split == "train"
    records = build_records(dataset_config, split, limit=limit)
    dataset = Phase2Dataset(
        records,
        scale=scale,
        augmentation=augmentation,
        is_training=is_training,
        patch_size=patch_size,
        patch_mode=patch_mode,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_training if shuffle is None else shuffle,
        num_workers=num_workers,
        collate_fn=collate_phase2_batch,
    )
