from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.codec.decoder.boundary_reconstruction import BoundaryReconstructionHead
from src.codec.grouping.metadata.group import GroupLevelMetadata
from src.codec.grouping.metadata.relation import RelationalGroupMetadata
from src.codec.group_local import SpectralGroupDecoder


def merge_weighted_grouped_spectral_patches(grouped: Tensor, weights: Tensor, level_meta: GroupLevelMetadata, num_bands: int | None = None) -> Tensor:
    if grouped.ndim != 5 or weights.ndim != 5:
        raise ValueError("grouped and weights must be B,G,C,H,W tensors")
    batch, groups, channels, height, width = grouped.shape
    if groups != level_meta.num_groups:
        raise ValueError(f"Expected {level_meta.num_groups} groups, got {groups}")
    bands = int(num_bands or level_meta.bands)
    output = grouped.new_zeros((batch, bands, height, width))
    denom = grouped.new_zeros((batch, bands, height, width))
    for group in level_meta.groups:
        length = group.length
        prediction = grouped[:, group.index, :length]
        confidence = weights[:, group.index, :length]
        output[:, group.start:group.end] += prediction * confidence
        denom[:, group.start:group.end] += confidence
    return output / denom.clamp_min(1.0e-6)


def merge_average_grouped_spectral_patches(grouped: Tensor, level_meta: GroupLevelMetadata, num_bands: int | None = None) -> Tensor:
    if grouped.ndim != 5:
        raise ValueError("grouped must be a B,G,C,H,W tensor")
    return merge_weighted_grouped_spectral_patches(grouped, torch.ones_like(grouped), level_meta, num_bands=num_bands)


class BoundaryConsistentGroupedDecoder(nn.Module):
    def __init__(self, metadata: RelationalGroupMetadata, config: dict):
        super().__init__()
        latent_cfg = config.get("latent", {})
        decoder_cfg = config.get("decoder", {})
        boundary_cfg = config.get("boundary", {})
        self.z_channels = int(latent_cfg.get("z_channels", latent_cfg.get("channels", 8)))
        self.boundary_channels = int(latent_cfg.get("boundary_channels", 8))
        hidden_channels = int(decoder_cfg.get("hidden_channels", config.get("encoder", {}).get("hidden_channels", 128)))
        num_res_blocks = int(decoder_cfg.get("num_res_blocks", config.get("encoder", {}).get("num_res_blocks", 4)))
        upsample_factor = int(decoder_cfg.get("upsample_factor", config.get("encoder", {}).get("downsample_factor", 2)))
        self.merge_mode = str(decoder_cfg.get("merge_mode", "confidence")).lower()
        if self.merge_mode in {"uniform", "mean"}:
            self.merge_mode = "average"
        if self.merge_mode not in {"confidence", "average"}:
            raise ValueError(f"Unsupported grouped decoder merge_mode: {self.merge_mode}")
        self.boundary_enabled = bool(boundary_cfg.get("enabled", True))
        self.use_boundary_updates = self.boundary_enabled and bool(decoder_cfg.get("use_boundary_updates", True))
        self.group_decoder = SpectralGroupDecoder(self.z_channels, hidden_channels, metadata.groups.max_width, num_res_blocks, upsample_factor)
        self.group_confidence = nn.Sequential(
            nn.Conv2d(self.z_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, metadata.groups.max_width, kernel_size=1),
            nn.Sigmoid(),
        )
        self.boundary_head = BoundaryReconstructionHead(self.boundary_channels, max(1, metadata.max_boundary_width), hidden_channels)

    def _decode_confidence(self, z: Tensor, output_size: tuple[int, int]) -> Tensor:
        batch, groups, channels, height, width = z.shape
        flat = z.reshape(batch * groups, channels, height, width)
        confidence = self.group_confidence(flat)
        confidence = torch.nn.functional.interpolate(confidence, size=output_size, mode="bilinear", align_corners=False)
        return confidence.reshape(batch, groups, confidence.shape[1], *output_size)

    def _apply_boundary_updates(
        self,
        grouped_prediction: Tensor,
        grouped_confidence: Tensor,
        left_updates: Tensor,
        right_updates: Tensor,
        boundary_confidence: Tensor,
        metadata: RelationalGroupMetadata,
    ) -> tuple[Tensor, Tensor]:
        if metadata.num_boundaries == 0 or not self.use_boundary_updates:
            return grouped_prediction, grouped_confidence
        prediction_deltas: list[Tensor] = []
        confidence_updates: list[Tensor] = []
        for boundary in metadata.boundaries:
            length = boundary.length
            left_group = metadata.groups.groups[boundary.left_group_index]
            right_group = metadata.groups.groups[boundary.right_group_index]
            left_offset = boundary.start - left_group.start
            right_offset = boundary.start - right_group.start
            left_slice = slice(left_offset, left_offset + length)
            right_slice = slice(right_offset, right_offset + length)
            update_left = left_updates[:, boundary.index, :length]
            update_right = right_updates[:, boundary.index, :length]
            conf = boundary_confidence[:, boundary.index, :length]
            prediction_delta = torch.zeros_like(grouped_prediction)
            prediction_delta[:, boundary.left_group_index, left_slice, :, :] = update_left
            prediction_delta[:, boundary.right_group_index, right_slice, :, :] = update_right
            prediction_deltas.append(prediction_delta)
            confidence_update = torch.zeros_like(grouped_confidence)
            confidence_update[:, boundary.left_group_index, left_slice, :, :] = conf
            confidence_update[:, boundary.right_group_index, right_slice, :, :] = conf
            confidence_updates.append(confidence_update)
        prediction = grouped_prediction + torch.stack(prediction_deltas, dim=0).sum(dim=0)
        confidence = torch.maximum(grouped_confidence, torch.stack(confidence_updates, dim=0).amax(dim=0))
        return prediction, confidence

    def forward(self, z: Tensor, b: Tensor, metadata: RelationalGroupMetadata, output_size: tuple[int, int]) -> tuple[Tensor, dict]:
        grouped_prediction = self.group_decoder(z, output_size)
        grouped_confidence = self._decode_confidence(z, output_size)
        target_size = output_size
        if self.use_boundary_updates:
            left_updates, right_updates, boundary_confidence = self.boundary_head(b)
            batch, boundary_count, boundary_channels, height, width = left_updates.shape
            left_updates = F.interpolate(left_updates.reshape(batch * boundary_count, boundary_channels, height, width), size=target_size, mode="bilinear", align_corners=False).reshape(batch, boundary_count, boundary_channels, *target_size)
            right_updates = F.interpolate(right_updates.reshape(batch * boundary_count, boundary_channels, height, width), size=target_size, mode="bilinear", align_corners=False).reshape(batch, boundary_count, boundary_channels, *target_size)
            boundary_confidence = F.interpolate(boundary_confidence.reshape(batch * boundary_count, boundary_channels, height, width), size=target_size, mode="bilinear", align_corners=False).reshape(batch, boundary_count, boundary_channels, *target_size)
            grouped_prediction, grouped_confidence = self._apply_boundary_updates(
                grouped_prediction,
                grouped_confidence,
                left_updates,
                right_updates,
                boundary_confidence,
                metadata,
            )
        else:
            batch, boundary_count = b.shape[0], b.shape[1]
            boundary_channels = self.boundary_head.max_boundary_width
            left_updates = z.new_zeros((batch, boundary_count, boundary_channels, *target_size))
            right_updates = z.new_zeros((batch, boundary_count, boundary_channels, *target_size))
            boundary_confidence = z.new_zeros((batch, boundary_count, boundary_channels, *target_size))
        if self.merge_mode == "average":
            reconstruction = merge_average_grouped_spectral_patches(grouped_prediction, metadata.groups, metadata.bands)
        else:
            reconstruction = merge_weighted_grouped_spectral_patches(grouped_prediction, grouped_confidence, metadata.groups, metadata.bands)
        return reconstruction, {
            "grouped_prediction": grouped_prediction,
            "grouped_confidence": grouped_confidence,
            "boundary_left_updates": left_updates,
            "boundary_right_updates": right_updates,
            "boundary_confidence": boundary_confidence,
        }
