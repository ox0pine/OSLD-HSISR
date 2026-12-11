from __future__ import annotations

from torch import Tensor, nn


class BoundaryReconstructionHead(nn.Module):
    def __init__(self, boundary_channels: int, max_boundary_width: int, hidden_channels: int):
        super().__init__()
        self.max_boundary_width = int(max_boundary_width)
        hidden_channels = max(int(hidden_channels), int(boundary_channels))
        self.body = nn.Sequential(
            nn.Conv2d(int(boundary_channels), hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.left_head = nn.Conv2d(hidden_channels, self.max_boundary_width, kernel_size=1)
        self.right_head = nn.Conv2d(hidden_channels, self.max_boundary_width, kernel_size=1)
        self.confidence_head = nn.Sequential(nn.Conv2d(hidden_channels, self.max_boundary_width, kernel_size=1), nn.Sigmoid())

    def forward(self, boundary_latents: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if boundary_latents.ndim != 5:
            raise ValueError(f"Expected B,E,C,H,W tensor, got {tuple(boundary_latents.shape)}")
        batch, boundary_count, channels, height, width = boundary_latents.shape
        flat = boundary_latents.reshape(batch * boundary_count, channels, height, width)
        features = self.body(flat)
        left = self.left_head(features)
        right = self.right_head(features)
        confidence = self.confidence_head(features)
        shape = (batch, boundary_count, self.max_boundary_width, height, width)
        return left.reshape(shape), right.reshape(shape), confidence.reshape(shape)
