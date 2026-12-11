from __future__ import annotations

import numpy as np

from src.metrics.image import validate_hwc_pair

_EPS = 1.0e-8


def compute_sam(pred: np.ndarray, target: np.ndarray) -> float:
    pred, target = validate_hwc_pair(pred, target)
    pred_flat = pred.reshape(-1, pred.shape[-1])
    target_flat = target.reshape(-1, target.shape[-1])
    numerator = np.sum(pred_flat * target_flat, axis=1)
    denominator = np.linalg.norm(pred_flat, axis=1) * np.linalg.norm(target_flat, axis=1)
    cosine = numerator / np.clip(denominator, _EPS, None)
    return float(np.mean(np.arccos(np.clip(cosine, -1.0, 1.0))))


def compute_ergas(pred: np.ndarray, target: np.ndarray, scale: int = 4) -> float:
    pred, target = validate_hwc_pair(pred, target)
    rmse = np.sqrt(np.mean((pred - target) ** 2, axis=(0, 1)))
    mean_ref = np.mean(target, axis=(0, 1))
    ratios = (rmse / np.clip(mean_ref, _EPS, None)) ** 2
    return float(100.0 / int(scale) * np.sqrt(np.mean(ratios)))
