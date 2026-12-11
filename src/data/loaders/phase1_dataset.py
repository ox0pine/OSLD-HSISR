from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from src.data.augmentation import D4Augmentation
from src.data.datasets import SampleRecord
from src.data.transforms import crop_aligned_pair, hwc_to_chw_tensor


class Phase1Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        records: Sequence[SampleRecord],
        augmentation: dict | None = None,
        is_training: bool = False,
        patch_size: int | None = None,
        patch_mode: str = "random",
    ):
        self.records = list(records)
        self.is_training = bool(is_training)
        self.augmentation_cfg = augmentation or {}
        self.train_only = bool(self.augmentation_cfg.get("train_only", True))
        self.augmentation = D4Augmentation.from_config(self.augmentation_cfg)
        self.use_augmentation = self.augmentation.enabled and (self.is_training or not self.train_only)
        self.patch_size = int(patch_size) if patch_size is not None else None
        self.patch_mode = str(patch_mode)

    def __len__(self) -> int:
        if self.use_augmentation and self.augmentation.is_virtual:
            return len(self.records) * self.augmentation.transform_count
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record_index = index
        transform_index = None
        if self.use_augmentation and self.augmentation.is_virtual:
            record_index = index // self.augmentation.transform_count
            transform_index = index % self.augmentation.transform_count
        record = self.records[record_index]
        hr = hwc_to_chw_tensor(record.hr)
        if self.patch_size is not None:
            hr, _ = crop_aligned_pair(hr, hr, self.patch_size, 1, self.patch_mode, index=index)
        if self.use_augmentation:
            hr = self.augmentation.apply(hr, transform_index=transform_index)
        return {
            "hr": hr,
            "dataset": record.dataset,
            "split": record.split,
            "sample_id": record.sample_id,
            "source_path": record.source_path,
        }


def collate_phase1_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "hr": torch.stack([item["hr"] for item in batch], dim=0),
        "dataset": [item["dataset"] for item in batch],
        "split": [item["split"] for item in batch],
        "sample_id": [item["sample_id"] for item in batch],
        "source_path": [item["source_path"] for item in batch],
    }
