from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from src.data.augmentation import D4Augmentation
from src.data.datasets import SampleRecord
from src.data.splits import lr_key_from_scale
from src.data.transforms import crop_aligned_pair, hwc_to_chw_tensor


class Phase2Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        records: Sequence[SampleRecord],
        lr_key: str | None = None,
        scale: int = 4,
        augmentation: dict | None = None,
        is_training: bool = False,
        patch_size: int | None = None,
        patch_mode: str = "random",
    ):
        self.records = list(records)
        self.scale = int(scale)
        self.lr_key = lr_key or lr_key_from_scale(self.scale)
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
        lr = hwc_to_chw_tensor(getattr(record, self.lr_key))
        hr, lr = crop_aligned_pair(hr, lr, self.patch_size, self.scale, self.patch_mode, index=index)
        if self.use_augmentation:
            hr, lr = self.augmentation.apply_to_many((hr, lr), transform_index=transform_index)
        return {
            "hr": hr,
            "lr": lr,
            "lr_key": self.lr_key,
            "dataset": record.dataset,
            "split": record.split,
            "sample_id": record.sample_id,
            "source_path": record.source_path,
        }


def collate_phase2_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "hr": torch.stack([item["hr"] for item in batch], dim=0),
        "lr": torch.stack([item["lr"] for item in batch], dim=0),
        "lr_key": batch[0]["lr_key"] if batch else None,
        "dataset": [item["dataset"] for item in batch],
        "split": [item["split"] for item in batch],
        "sample_id": [item["sample_id"] for item in batch],
        "source_path": [item["source_path"] for item in batch],
    }
