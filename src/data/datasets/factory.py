from __future__ import annotations

from src.data.datasets.base_hsi import BaseHSIDataset
from src.data.datasets.patch_hsi import PatchHSIDataset


def build_dataset(config: dict) -> BaseHSIDataset:
    dataset_type = str(config.get("type", "patch_hsi")).lower()
    if dataset_type == "patch_hsi":
        return PatchHSIDataset(config)
    raise ValueError(f"Unsupported dataset type: {dataset_type}")
