from __future__ import annotations

from torch import Tensor, nn


def _valid_group_count(channels: int, requested: int = 8) -> int:
    for groups in range(min(requested, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class GroupWiseSpatialBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        hidden_channels: int | None = None,
        kernel_size: int = 3,
        norm_groups: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        out_channels = int(out_channels or in_channels)
        hidden_channels = int(hidden_channels or out_channels)
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size, padding=padding),
            nn.GroupNorm(_valid_group_count(hidden_channels, norm_groups), hidden_channels),
            nn.SiLU(),
            nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size, padding=padding),
            nn.GroupNorm(_valid_group_count(out_channels, norm_groups), out_channels),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)
        self.activation = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected B,G,C,H,W tensor, got {tuple(x.shape)}")
        batch, groups, channels, height, width = x.shape
        flat = x.reshape(batch * groups, channels, height, width)
        out = self.block(flat) + self.skip(flat)
        out = self.activation(out)
        return out.reshape(batch, groups, out.shape[1], height, width)
