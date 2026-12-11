from __future__ import annotations

from typing import Any

import torch.nn.functional as F
from torch import Tensor, nn

from src.diffusion.process.targets import StructuredLatentState


def spectral_cosine_surrogate(pred: Tensor, target: Tensor, eps: float = 1.0e-8) -> Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    dot = (pred * target).sum(dim=1)
    pred_norm = pred.square().sum(dim=1).sqrt()
    target_norm = target.square().sum(dim=1).sqrt()
    cosine = dot / (pred_norm * target_norm).clamp_min(float(eps))
    return (1.0 - cosine.clamp(-1.0, 1.0)).mean()


class StructuredDistillationLoss(nn.Module):
    def __init__(
        self,
        *,
        endpoint_weight: float = 1.0,
        gt_latent_weight: float = 0.5,
        reconstruction_weight: float = 0.25,
        reconstruction_cos_weight: float = 0.05,
        boundary_weight: float = 0.5,
        eps: float = 1.0e-6,
    ):
        super().__init__()
        self.endpoint_weight = float(endpoint_weight)
        self.gt_latent_weight = float(gt_latent_weight)
        self.reconstruction_weight = float(reconstruction_weight)
        self.reconstruction_cos_weight = float(reconstruction_cos_weight)
        self.boundary_weight = float(boundary_weight)
        self.eps = float(eps)

    @classmethod
    def from_config(cls, losses: dict[str, Any] | None) -> "StructuredDistillationLoss":
        loss_cfg = losses or {}
        return cls(
            endpoint_weight=loss_cfg.get("endpoint_weight", loss_cfg.get("distill_weight", 1.0)),
            gt_latent_weight=loss_cfg.get("gt_latent_weight", 0.5),
            reconstruction_weight=loss_cfg.get("reconstruction_weight", loss_cfg.get("decode_recon_weight", 0.25)),
            reconstruction_cos_weight=loss_cfg.get("reconstruction_cos_weight", loss_cfg.get("decode_cos_weight", 0.05)),
            boundary_weight=loss_cfg.get("boundary_weight", loss_cfg.get("b_weight", 0.5)),
            eps=loss_cfg.get("eps", 1.0e-6),
        )

    def _zero(self, reference: StructuredLatentState) -> Tensor:
        return reference.z.mean() * 0.0

    def _branch_l1(self, prediction: StructuredLatentState, target: StructuredLatentState) -> tuple[Tensor, Tensor]:
        z_loss = F.l1_loss(prediction.z, target.z.detach())
        b_loss = F.l1_loss(prediction.b, target.b.detach())
        return z_loss, b_loss

    def _reconstruction_loss(self, decoded_sr: Tensor | None, decoded_hr: Tensor | None, reference: StructuredLatentState) -> tuple[Tensor, Tensor, Tensor]:
        if decoded_sr is None or decoded_hr is None:
            zero = self._zero(reference)
            return zero, zero, zero
        recon_l1 = F.l1_loss(decoded_sr, decoded_hr)
        recon_cos = spectral_cosine_surrogate(decoded_sr, decoded_hr, eps=self.eps) if self.reconstruction_cos_weight > 0.0 else recon_l1 * 0.0
        return recon_l1 + self.reconstruction_cos_weight * recon_cos, recon_l1, recon_cos

    def forward(
        self,
        prediction: StructuredLatentState,
        teacher: StructuredLatentState | None = None,
        *,
        gt: StructuredLatentState | None = None,
        decoded_sr: Tensor | None = None,
        decoded_hr: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if self.endpoint_weight > 0.0:
            if teacher is None:
                raise ValueError("teacher target is required when endpoint_weight > 0")
            endpoint_z, endpoint_b = self._branch_l1(prediction, teacher)
            endpoint = self.endpoint_weight * (endpoint_z + self.boundary_weight * endpoint_b)
        else:
            endpoint_z = self._zero(prediction)
            endpoint_b = self._zero(prediction)
            endpoint = self._zero(prediction)

        if gt is not None and self.gt_latent_weight > 0.0:
            gt_z, gt_b = self._branch_l1(prediction, gt)
            gt_latent = self.gt_latent_weight * (gt_z + self.boundary_weight * gt_b)
        else:
            gt_z = self._zero(prediction)
            gt_b = self._zero(prediction)
            gt_latent = self._zero(prediction)

        rec_raw, rec_l1, rec_cos = self._reconstruction_loss(decoded_sr, decoded_hr, prediction)
        reconstruction = self.reconstruction_weight * rec_raw

        total = endpoint + gt_latent + reconstruction
        return {
            "total": total,
            "endpoint": endpoint,
            "endpoint_z": endpoint_z,
            "endpoint_b": endpoint_b,
            "gt_latent": gt_latent,
            "gt_z": gt_z,
            "gt_b": gt_b,
            "reconstruction": reconstruction,
            "reconstruction_l1": rec_l1,
            "reconstruction_cos": rec_cos,
        }
