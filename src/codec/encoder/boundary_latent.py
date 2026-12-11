from __future__ import annotations

import torch
from torch import Tensor, nn

from src.codec.grouping.metadata.relation import RelationalGroupMetadata


class BoundaryLatentEncoder(nn.Module):
    def __init__(self, z_channels: int, boundary_channels: int):
        super().__init__()
        self.boundary_channels = int(boundary_channels)
        in_channels = int(z_channels) * 3
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, max(in_channels, self.boundary_channels), kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(max(in_channels, self.boundary_channels), self.boundary_channels, kernel_size=3, padding=1),
        )

    def forward(self, z: Tensor, metadata: RelationalGroupMetadata) -> Tensor:
        batch, _, _, height, width = z.shape
        if metadata.num_boundaries == 0:
            return z.new_zeros((batch, 1, self.boundary_channels, height, width))
        left = z.index_select(1, metadata.relations.boundary_to_groups[:, 0].to(z.device))
        right = z.index_select(1, metadata.relations.boundary_to_groups[:, 1].to(z.device))
        diff = torch.abs(left - right)
        stacked = torch.cat([left, right, diff], dim=2)
        flat = stacked.reshape(batch * stacked.shape[1], stacked.shape[2], height, width)
        boundary = self.project(flat)
        return boundary.reshape(batch, stacked.shape[1], self.boundary_channels, height, width)
