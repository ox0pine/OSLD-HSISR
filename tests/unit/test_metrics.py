import math

import numpy as np
import pytest

from src.metrics.image import compute_psnr
from src.metrics.tables import compute_all_metrics


def test_identity_metrics_are_reasonable() -> None:
    target = np.ones((16, 16, 8), dtype=np.float32) * 0.5
    metrics = compute_all_metrics(target, target, scale=4)
    assert math.isinf(metrics["psnr"])
    assert abs(metrics["ssim"] - 1.0) < 1e-6
    assert abs(metrics["sam"]) < 1e-6
    assert abs(metrics["ergas"]) < 1e-6


def test_psnr_matches_bandwise_mean_psnr() -> None:
    target = np.zeros((2, 2, 2), dtype=np.float32)
    pred = np.zeros((2, 2, 2), dtype=np.float32)
    pred[..., 0] = 0.1
    pred[..., 1] = 0.2
    expected_band0 = 20.0 * math.log10(1.0) - 10.0 * math.log10(0.01)
    expected_band1 = 20.0 * math.log10(1.0) - 10.0 * math.log10(0.04)
    assert abs(compute_psnr(pred, target) - (expected_band0 + expected_band1) / 2.0) < 1e-6


def test_metrics_require_matching_hwc_shapes() -> None:
    with pytest.raises(ValueError):
        compute_psnr(np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2), dtype=np.float32))
