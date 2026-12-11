from __future__ import annotations

from torch import Tensor, nn

from src.codec.group_local.blocks import ConvBlock, ResidualBlock


class SpectralGroupEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, latent_channels: int, num_res_blocks: int, downsample_factor: int):
        super().__init__()
        if downsample_factor not in (1, 2, 4):
            raise ValueError("downsample_factor must be one of 1, 2, 4")
        layers: list[nn.Module] = [ConvBlock(in_channels, hidden_channels)]
        current_factor = 1
        while current_factor < int(downsample_factor):
            layers.append(ConvBlock(hidden_channels, hidden_channels, stride=2))
            current_factor *= 2
        for _ in range(int(num_res_blocks)):
            layers.append(ResidualBlock(hidden_channels))
        layers.append(nn.Conv2d(int(hidden_channels), int(latent_channels), kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, grouped: Tensor) -> Tensor:
        if grouped.ndim != 5:
            raise ValueError(f"Expected B,G,C,H,W tensor, got {tuple(grouped.shape)}")
        batch, groups, channels, height, width = grouped.shape
        encoded = self.net(grouped.reshape(batch * groups, channels, height, width))
        return encoded.reshape(batch, groups, encoded.shape[1], encoded.shape[2], encoded.shape[3])
