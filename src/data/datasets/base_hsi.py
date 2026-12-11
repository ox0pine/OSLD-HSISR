from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.data.io import REQUIRED_KEYS, load_mat_file, to_float32, validate_required_keys


@dataclass(frozen=True)
class SampleRecord:
    dataset: str
    split: str
    sample_id: str
    source_path: str
    hr: np.ndarray
    lrx4: np.ndarray
    lrx8: np.ndarray


class BaseHSIDataset(ABC):
    required_keys = REQUIRED_KEYS

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.name = str(config["name"])
        self.root = Path(config["root"])
        self.expected_bands = int(config.get("bands", config["expected_bands"]))
        self.splits = dict(config.get("splits", {"train": "train", "val": "val", "test": "test"}))

    def get_split_dir(self, split: str) -> Path:
        if split not in self.splits:
            raise KeyError(f"Unsupported split {split!r} for dataset {self.name}")
        return self.root / self.splits[split]

    @abstractmethod
    def list_files(self, split: str) -> list[Path]:
        raise NotImplementedError

    @abstractmethod
    def iter_split(self, split: str, limit: int | None = None) -> list[SampleRecord]:
        raise NotImplementedError

    def load_payload(self, path: Path) -> dict[str, Any]:
        payload = load_mat_file(path)
        missing = validate_required_keys(payload, self.required_keys)
        if missing:
            raise KeyError(f"{path} missing keys: {missing}")
        loaded: dict[str, Any] = {}
        for key in self.required_keys:
            array = to_float32(payload[key])
            if array.shape[-1] != self.expected_bands:
                raise ValueError(f"{path}:{key} expected {self.expected_bands} bands, got {array.shape[-1]}")
            loaded[key] = array
        return loaded

    def _make_record(
        self,
        split: str,
        sample_id: str,
        source_path: Path,
        hr: np.ndarray,
        lrx4: np.ndarray,
        lrx8: np.ndarray,
    ) -> SampleRecord:
        return SampleRecord(
            dataset=self.name,
            split=split,
            sample_id=sample_id,
            source_path=str(source_path),
            hr=hr,
            lrx4=lrx4,
            lrx8=lrx8,
        )
