from __future__ import annotations

import math

import numpy as np
from skimage.metrics import structural_similarity

_EPS = 1.0e-8


def validate_hwc_pair(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if pred.shape != target.shape:
        raise ValueError(f"pred and target shape mismatch: {pred.shape} vs {target.shape}")
    if pred.ndim != 3:
        raise ValueError(f"Expected HWC arrays, got shape {pred.shape}")
    return pred, target


def compute_psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    pred, target = validate_hwc_pair(pred, target)
    scores: list[float] = []
    for band in range(pred.shape[-1]):
        mse = float(np.mean((pred[..., band] - target[..., band]) ** 2))
        if mse <= _EPS:
            scores.append(float("inf"))
        else:
            scores.append(float(20.0 * math.log10(data_range) - 10.0 * math.log10(mse)))
    if all(math.isinf(score) for score in scores):
        return float("inf")
    return float(np.mean([score for score in scores if not math.isinf(score)]))


def _ssim_win_size(height: int, width: int) -> int | None:
    size = min(height, width, 7)
    if size < 3:
        return None
    return size if size % 2 == 1 else size - 1


def compute_ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    pred, target = validate_hwc_pair(pred, target)
    win_size = _ssim_win_size(pred.shape[0], pred.shape[1])
    scores: list[float] = []
    for band in range(pred.shape[-1]):
        kwargs = {"data_range": data_range}
        if win_size is not None:
            kwargs["win_size"] = win_size
        scores.append(float(structural_similarity(target[..., band], pred[..., band], **kwargs)))
    return float(np.mean(scores))
