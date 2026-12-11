from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

REQUIRED_KEYS = ("hr", "lrx4", "lrx8")


def load_mat_file(path: Path | str) -> dict[str, Any]:
    payload = loadmat(Path(path))
    return {key: value for key, value in payload.items() if not key.startswith("__")}


def validate_required_keys(payload: dict[str, Any], required_keys: tuple[str, ...] = REQUIRED_KEYS) -> list[str]:
    return [key for key in required_keys if key not in payload]


def to_float32(array: np.ndarray) -> np.ndarray:
    if array.dtype == np.float32:
        return array
    return array.astype(np.float32, copy=False)


def array_stats(array: np.ndarray) -> dict[str, Any]:
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
    }
