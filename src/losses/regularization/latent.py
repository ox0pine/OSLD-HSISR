from __future__ import annotations

import torch
from torch import Tensor

from src.codec.models.types import GroupedLatentState


def _tensor_scale_regularization(value: Tensor) -> Tensor:
    return value.square().mean()


def _tensor_stability_regularization(value: Tensor, max_std: float = 2.0) -> Tensor:
    flat = value.flatten(2)
    std = flat.std(dim=-1).mean()
    return (std - max_std).clamp_min(0.0).square()


def latent_scale_regularization(latents: GroupedLatentState) -> Tensor:
    losses = [_tensor_scale_regularization(latents.z), _tensor_scale_regularization(latents.b), _tensor_scale_regularization(latents.m)]
    return torch.stack(losses).mean()


def latent_stability_regularization(latents: GroupedLatentState, max_std: float = 2.0) -> Tensor:
    losses = [
        _tensor_stability_regularization(latents.z, max_std=max_std),
        _tensor_stability_regularization(latents.b, max_std=max_std),
        _tensor_stability_regularization(latents.m.unsqueeze(-1), max_std=max_std),
    ]
    return torch.stack(losses).mean()


def latent_regularization(latents: GroupedLatentState, scale_weight: float = 1.0, stability_weight: float = 1.0) -> Tensor:
    return scale_weight * latent_scale_regularization(latents) + stability_weight * latent_stability_regularization(latents)
