from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.codec.decoder.merge.overlap_merge import overlap_consistency_loss
from src.codec.grouping.metadata.relation import RelationalGroupMetadata
from src.codec.models.types import CodecOutput
from src.losses.reconstruction.l1 import reconstruction_l1
from src.losses.regularization.latent import latent_regularization
from src.losses.spectral.sam import spectral_angle_loss


def spectral_gradient_loss(prediction: Tensor, target: Tensor) -> Tensor:
    if prediction.shape[1] < 2:
        return prediction.sum() * 0.0
    return F.l1_loss(prediction[:, 1:] - prediction[:, :-1], target[:, 1:] - target[:, :-1])


def spectral_curvature_loss(prediction: Tensor, target: Tensor) -> Tensor:
    if prediction.shape[1] < 3:
        return prediction.sum() * 0.0
    pred = prediction[:, 2:] - 2.0 * prediction[:, 1:-1] + prediction[:, :-2]
    ref = target[:, 2:] - 2.0 * target[:, 1:-1] + target[:, :-2]
    return F.l1_loss(pred, ref)


def high_frequency_loss(prediction: Tensor, target: Tensor, kernel_size: int = 5) -> Tensor:
    padding = int(kernel_size) // 2
    pred_low = F.avg_pool2d(prediction, kernel_size=kernel_size, stride=1, padding=padding)
    target_low = F.avg_pool2d(target, kernel_size=kernel_size, stride=1, padding=padding)
    return F.l1_loss(prediction - pred_low, target - target_low)


def ssim_proxy_loss(prediction: Tensor, target: Tensor, data_range: float = 1.0) -> Tensor:
    dims = (-1, -2)
    pred_mean = prediction.mean(dim=dims, keepdim=True)
    target_mean = target.mean(dim=dims, keepdim=True)
    pred_var = ((prediction - pred_mean) ** 2).mean(dim=dims, keepdim=True)
    target_var = ((target - target_mean) ** 2).mean(dim=dims, keepdim=True)
    covariance = ((prediction - pred_mean) * (target - target_mean)).mean(dim=dims, keepdim=True)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    score = ((2.0 * pred_mean * target_mean + c1) * (2.0 * covariance + c2)) / ((pred_mean.square() + target_mean.square() + c1) * (pred_var + target_var + c2)).clamp_min(1e-8)
    return 1.0 - score.mean()


def boundary_consistency_loss(grouped_prediction: Tensor, metadata: RelationalGroupMetadata) -> Tensor:
    losses: list[Tensor] = []
    for boundary in metadata.boundaries:
        left_group = metadata.groups.groups[boundary.left_group_index]
        right_group = metadata.groups.groups[boundary.right_group_index]
        left_offset = boundary.start - left_group.start
        right_offset = boundary.start - right_group.start
        length = boundary.length
        left_slice = grouped_prediction[:, boundary.left_group_index, left_offset : left_offset + length]
        right_slice = grouped_prediction[:, boundary.right_group_index, right_offset : right_offset + length]
        losses.append(F.l1_loss(left_slice, right_slice))
    if not losses:
        return grouped_prediction.sum() * 0.0
    return torch.stack(losses).mean()


class CodecLoss(nn.Module):
    def __init__(
        self,
        rec_weight: float = 1.0,
        rec_l1_weight: float = 0.1,
        sam_weight: float = 0.2,
        overlap_weight: float = 0.15,
        boundary_weight: float = 0.15,
        latent_reg_weight: float = 1e-4,
        spectral_gradient_weight: float = 0.1,
        spectral_curvature_weight: float = 0.05,
        ssim_weight: float = 0.05,
        highfreq_weight: float = 0.1,
        highfreq_kernel_size: int = 5,
        confidence_reg_weight: float = 0.01,
        memory_reg_weight: float = 0.001,
    ):
        super().__init__()
        self.rec_weight = float(rec_weight)
        self.rec_l1_weight = float(rec_l1_weight)
        self.sam_weight = float(sam_weight)
        self.overlap_weight = float(overlap_weight)
        self.boundary_weight = float(boundary_weight)
        self.latent_reg_weight = float(latent_reg_weight)
        self.spectral_gradient_weight = float(spectral_gradient_weight)
        self.spectral_curvature_weight = float(spectral_curvature_weight)
        self.ssim_weight = float(ssim_weight)
        self.highfreq_weight = float(highfreq_weight)
        self.highfreq_kernel_size = int(highfreq_kernel_size)
        self.confidence_reg_weight = float(confidence_reg_weight)
        self.memory_reg_weight = float(memory_reg_weight)

    @classmethod
    def from_config(cls, config: dict) -> "CodecLoss":
        cfg = config.get("loss", config)
        return cls(
            rec_weight=cfg.get("rec_weight", 1.0),
            rec_l1_weight=cfg.get("rec_l1_weight", 0.1),
            sam_weight=cfg.get("sam_weight", 0.2),
            overlap_weight=cfg.get("overlap_weight", 0.15),
            boundary_weight=cfg.get("boundary_weight", 0.15),
            latent_reg_weight=cfg.get("latent_reg_weight", 1e-4),
            spectral_gradient_weight=cfg.get("spectral_gradient_weight", 0.1),
            spectral_curvature_weight=cfg.get("spectral_curvature_weight", 0.05),
            ssim_weight=cfg.get("ssim_weight", 0.05),
            highfreq_weight=cfg.get("highfreq_weight", 0.1),
            highfreq_kernel_size=cfg.get("highfreq_kernel_size", 5),
            confidence_reg_weight=cfg.get("confidence_reg_weight", 0.01),
            memory_reg_weight=cfg.get("memory_reg_weight", 0.001),
        )

    def forward(self, output: CodecOutput, target: Tensor) -> dict[str, Tensor]:
        reconstruction = output.reconstruction
        rec = F.mse_loss(reconstruction, target)
        rec_l1 = reconstruction_l1(reconstruction, target)
        sam = spectral_angle_loss(reconstruction, target)
        grouped_prediction = output.aux.get("grouped_prediction")
        metadata = output.aux.get("metadata")
        grouped_confidence = output.aux.get("grouped_confidence")
        if grouped_prediction is not None and metadata is not None:
            overlap = overlap_consistency_loss(grouped_prediction, metadata.groups)
            boundary = boundary_consistency_loss(grouped_prediction, metadata)
        else:
            overlap = rec * 0.0
            boundary = rec * 0.0
        latent_reg = latent_regularization(output.latents)
        spectral_gradient = spectral_gradient_loss(reconstruction, target)
        spectral_curvature = spectral_curvature_loss(reconstruction, target)
        ssim = ssim_proxy_loss(reconstruction, target)
        highfreq = high_frequency_loss(reconstruction, target, self.highfreq_kernel_size)
        confidence_reg = grouped_confidence.mean() if grouped_confidence is not None else rec * 0.0
        memory_reg = output.latents.m.square().mean()
        total = (
            self.rec_weight * rec
            + self.rec_l1_weight * rec_l1
            + self.sam_weight * sam
            + self.overlap_weight * overlap
            + self.boundary_weight * boundary
            + self.latent_reg_weight * latent_reg
            + self.spectral_gradient_weight * spectral_gradient
            + self.spectral_curvature_weight * spectral_curvature
            + self.ssim_weight * ssim
            + self.highfreq_weight * highfreq
            + self.confidence_reg_weight * confidence_reg
            + self.memory_reg_weight * memory_reg
        )
        return {
            "total": total,
            "rec": rec,
            "rec_l1": rec_l1,
            "sam": sam,
            "overlap": overlap,
            "boundary": boundary,
            "latent_reg": latent_reg,
            "spectral_gradient": spectral_gradient,
            "spectral_curvature": spectral_curvature,
            "ssim": ssim,
            "highfreq": highfreq,
            "confidence_reg": confidence_reg,
            "memory_reg": memory_reg,
        }
