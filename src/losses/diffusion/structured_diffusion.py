from __future__ import annotations

from typing import Any

import torch.nn.functional as F
from torch import Tensor, nn

from src.diffusion.process.targets import StructuredLatentState
from src.losses.reconstruction.l1 import reconstruction_l1
from src.losses.spectral.sam import spectral_angle_loss


class StructuredDiffusionLoss(nn.Module):
    def __init__(
        self,
        diffusion_weight: float = 1.0,
        z_weight: float = 1.0,
        b_weight: float = 0.5,
        x0_weight: float = 0.0,
        decode_recon_weight: float = 0.0,
        decode_recon_type: str = "l1",
        decode_sam_weight: float = 0.0,
        latent_reg_weight: float = 0.0,
    ):
        super().__init__()
        self.diffusion_weight = float(diffusion_weight)
        self.z_weight = float(z_weight)
        self.b_weight = float(b_weight)
        self.x0_weight = float(x0_weight)
        self.decode_recon_weight = float(decode_recon_weight)
        self.decode_recon_type = str(decode_recon_type).lower()
        self.decode_sam_weight = float(decode_sam_weight)
        self.latent_reg_weight = float(latent_reg_weight)

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> "StructuredDiffusionLoss":
        cfg = config or {}
        return cls(
            diffusion_weight=cfg.get("diffusion_weight", 1.0),
            z_weight=cfg.get("z_weight", 1.0),
            b_weight=cfg.get("b_weight", 0.5),
            x0_weight=cfg.get("x0_weight", 0.0),
            decode_recon_weight=cfg.get("decode_recon_weight", 0.0),
            decode_recon_type=cfg.get("decode_recon_type", "l1"),
            decode_sam_weight=cfg.get("decode_sam_weight", 0.0),
            latent_reg_weight=cfg.get("latent_reg_weight", 0.0),
        )

    @staticmethod
    def _weighted_mse(pred: Tensor, target: Tensor, sample_weight: Tensor | None = None) -> Tensor:
        loss = (pred - target).square().reshape(pred.shape[0], -1).mean(dim=1)
        if sample_weight is not None:
            weight = sample_weight.to(device=loss.device, dtype=loss.dtype)
            return (loss * weight).mean()
        return loss.mean()

    def forward(
        self,
        prediction: StructuredLatentState,
        target: StructuredLatentState,
        sample_weight: Tensor | None = None,
        x0_prediction: StructuredLatentState | None = None,
        x0_target: StructuredLatentState | None = None,
        decoded_sr: Tensor | None = None,
        decoded_hr: Tensor | None = None,
    ) -> dict[str, Tensor]:
        z_loss = self._weighted_mse(prediction.z, target.z, sample_weight=sample_weight)
        b_loss = self._weighted_mse(prediction.b, target.b, sample_weight=sample_weight)
        diffusion = self.diffusion_weight * (self.z_weight * z_loss + self.b_weight * b_loss)
        x0 = diffusion * 0.0
        if self.x0_weight > 0.0 and x0_prediction is not None and x0_target is not None:
            x0 = self.x0_weight * (
                self.z_weight * self._weighted_mse(x0_prediction.z, x0_target.z, sample_weight=sample_weight)
                + self.b_weight * self._weighted_mse(x0_prediction.b, x0_target.b, sample_weight=sample_weight)
            )
        decode_recon = diffusion * 0.0
        decode_sam = diffusion * 0.0
        if decoded_sr is not None and decoded_hr is not None:
            if self.decode_recon_weight > 0.0:
                if self.decode_recon_type == "mse":
                    decode_recon = self.decode_recon_weight * F.mse_loss(decoded_sr, decoded_hr)
                else:
                    decode_recon = self.decode_recon_weight * reconstruction_l1(decoded_sr, decoded_hr)
            if self.decode_sam_weight > 0.0:
                decode_sam = self.decode_sam_weight * spectral_angle_loss(decoded_sr, decoded_hr)
        latent_reg = diffusion * 0.0
        if self.latent_reg_weight > 0.0 and x0_prediction is not None:
            latent_reg = self.latent_reg_weight * (x0_prediction.z.square().mean() + x0_prediction.b.square().mean())
        total = diffusion + x0 + decode_recon + decode_sam + latent_reg
        return {
            "total": total,
            "diffusion": diffusion,
            "z": z_loss,
            "b": b_loss,
            "x0": x0,
            "decode_recon": decode_recon,
            "decode_sam": decode_sam,
            "latent_reg": latent_reg,
        }
