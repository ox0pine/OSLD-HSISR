from __future__ import annotations

import torch
from torch import Tensor


def spectral_angle_loss(pred: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    dot = (pred * target).sum(dim=1)
    pred_norm = pred.square().sum(dim=1).sqrt()
    target_norm = target.square().sum(dim=1).sqrt()
    cosine = dot / (pred_norm * target_norm).clamp_min(eps)
    return torch.acos(cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)).mean()
