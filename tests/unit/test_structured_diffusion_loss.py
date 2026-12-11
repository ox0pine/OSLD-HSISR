from __future__ import annotations

import torch

from src.diffusion.process.targets import StructuredLatentState
from src.losses.diffusion import StructuredDiffusionLoss, StructuredDistillationLoss


def test_structured_diffusion_loss_returns_finite_components() -> None:
    loss_fn = StructuredDiffusionLoss.from_config(
        {
            "diffusion_weight": 1.0,
            "z_weight": 1.0,
            "b_weight": 0.5,
            "x0_weight": 0.1,
            "latent_reg_weight": 0.01,
        }
    )
    prediction = StructuredLatentState(
        z=torch.randn(2, 3, 4, 8, 8),
        b=torch.randn(2, 2, 5, 8, 8),
    )
    target = StructuredLatentState(
        z=torch.randn(2, 3, 4, 8, 8),
        b=torch.randn(2, 2, 5, 8, 8),
    )
    losses = loss_fn(prediction, target, x0_prediction=prediction, x0_target=target)
    assert torch.isfinite(losses["total"])
    assert losses["z"] >= 0
    assert losses["b"] >= 0


def test_structured_distillation_loss_uses_endpoint_gt_and_reconstruction() -> None:
    loss_fn = StructuredDistillationLoss.from_config(
        {
            "endpoint_weight": 1.0,
            "gt_latent_weight": 0.5,
            "reconstruction_weight": 0.25,
            "reconstruction_cos_weight": 0.0,
            "boundary_weight": 0.5,
        }
    )
    prediction = StructuredLatentState(
        z=torch.ones(1, 2, 1, 2, 2),
        b=torch.ones(1, 1, 1, 2, 2),
    )
    teacher = StructuredLatentState(
        z=torch.zeros_like(prediction.z),
        b=torch.zeros_like(prediction.b),
    )
    gt = StructuredLatentState(
        z=2.0 * torch.ones_like(prediction.z),
        b=2.0 * torch.ones_like(prediction.b),
    )
    decoded_sr = torch.ones(1, 3, 2, 2)
    decoded_hr = torch.zeros_like(decoded_sr)

    losses = loss_fn(prediction, teacher, gt=gt, decoded_sr=decoded_sr, decoded_hr=decoded_hr)

    assert torch.isclose(losses["endpoint_z"], torch.tensor(1.0))
    assert torch.isclose(losses["endpoint_b"], torch.tensor(1.0))
    assert torch.isclose(losses["endpoint"], torch.tensor(1.5))
    assert torch.isclose(losses["gt_latent"], torch.tensor(0.75))
    assert torch.isclose(losses["reconstruction"], torch.tensor(0.25))
    assert torch.isclose(losses["total"], torch.tensor(2.5))


def test_structured_distillation_loss_can_disable_teacher_endpoint() -> None:
    loss_fn = StructuredDistillationLoss.from_config(
        {
            "endpoint_weight": 0.0,
            "gt_latent_weight": 0.5,
            "reconstruction_weight": 0.25,
            "reconstruction_cos_weight": 0.0,
            "boundary_weight": 0.5,
        }
    )
    prediction = StructuredLatentState(
        z=torch.ones(1, 2, 1, 2, 2),
        b=torch.ones(1, 1, 1, 2, 2),
    )
    gt = StructuredLatentState(
        z=2.0 * torch.ones_like(prediction.z),
        b=2.0 * torch.ones_like(prediction.b),
    )
    decoded_sr = torch.ones(1, 3, 2, 2)
    decoded_hr = torch.zeros_like(decoded_sr)

    losses = loss_fn(prediction, None, gt=gt, decoded_sr=decoded_sr, decoded_hr=decoded_hr)

    assert torch.isclose(losses["endpoint"], torch.tensor(0.0))
    assert torch.isclose(losses["endpoint_z"], torch.tensor(0.0))
    assert torch.isclose(losses["endpoint_b"], torch.tensor(0.0))
    assert torch.isclose(losses["gt_latent"], torch.tensor(0.75))
    assert torch.isclose(losses["reconstruction"], torch.tensor(0.25))
    assert torch.isclose(losses["total"], torch.tensor(1.0))
