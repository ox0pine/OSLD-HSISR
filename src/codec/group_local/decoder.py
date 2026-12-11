from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from src.codec.group_local.blocks import ConvBlock, ResidualBlock


def _align_spatial(x: Tensor, size: tuple[int, int]) -> Tensor:
    if x.shape[-2:] == size:
        return x
    if x.ndim == 5:
        batch, groups, channels, height, width = x.shape
        y = F.interpolate(x.reshape(batch * groups, channels, height, width), size=size, mode="bilinear", align_corners=False)
        return y.reshape(batch, groups, channels, *size)
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class SpectralGroupDecoder(nn.Module):
    def __init__(self, latent_channels: int, hidden_channels: int, out_channels: int, num_res_blocks: int, upsample_factor: int):
        super().__init__()
        if upsample_factor not in (1, 2, 4):
            raise ValueError("upsample_factor must be one of 1, 2, 4")
        layers: list[nn.Module] = [ConvBlock(latent_channels, hidden_channels)]
        for _ in range(int(num_res_blocks)):
            layers.append(ResidualBlock(hidden_channels))
        self.body = nn.Sequential(*layers)
        self.upsample_factor = int(upsample_factor)
        self.head = nn.Sequential(
            ConvBlock(hidden_channels, hidden_channels),
            nn.Conv2d(int(hidden_channels), int(out_channels), kernel_size=3, padding=1),
        )

    def forward(self, latents: Tensor, output_size: tuple[int, int] | None = None) -> Tensor:
        if latents.ndim != 5:
            raise ValueError(f"Expected B,G,C,H,W tensor, got {tuple(latents.shape)}")
        batch, groups, channels, height, width = latents.shape
        decoded = self.body(latents.reshape(batch * groups, channels, height, width))
        if self.upsample_factor > 1:
            decoded = F.interpolate(decoded, scale_factor=self.upsample_factor, mode="bilinear", align_corners=False)
        decoded = self.head(decoded)
        grouped = decoded.reshape(batch, groups, decoded.shape[1], decoded.shape[2], decoded.shape[3])
        if output_size is not None:
            grouped = _align_spatial(grouped, output_size)
        return grouped
