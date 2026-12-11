from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from src.metrics.image import compute_psnr, compute_ssim
from src.metrics.spectral import compute_ergas, compute_sam


def compute_all_metrics(pred: np.ndarray, target: np.ndarray, scale: int = 4, data_range: float = 1.0) -> dict[str, float]:
    return {
        "psnr": compute_psnr(pred, target, data_range=data_range),
        "ssim": compute_ssim(pred, target, data_range=data_range),
        "sam": compute_sam(pred, target),
        "ergas": compute_ergas(pred, target, scale=scale),
    }


def mean_metric_rows(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    rows = list(rows)
    if not rows:
        return {}
    metric_names = [key for key, value in rows[0].items() if isinstance(value, (float, int))]
    return {key: float(np.mean([row[key] for row in rows if key in row])) for key in metric_names}
