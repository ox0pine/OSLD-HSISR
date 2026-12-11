from __future__ import annotations

import torch
from torch import Tensor, nn

from src.codec.grouping.metadata.relation import GroupRelationState


class BoundaryExchangeBlock(nn.Module):
    def __init__(self, z_channels: int, boundary_channels: int):
        super().__init__()
        fused_channels = int(z_channels) * 2 + int(boundary_channels)
        hidden_channels = max(fused_channels, int(boundary_channels), int(z_channels))
        self.boundary_update = nn.Sequential(
            nn.Conv2d(fused_channels, hidden_channels, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, int(boundary_channels), kernel_size=3, padding=1),
        )
        self.group_update = nn.Sequential(
            nn.Conv2d(fused_channels, hidden_channels, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, int(z_channels), kernel_size=3, padding=1),
        )

    def forward(self, z: Tensor, b: Tensor, relations: GroupRelationState) -> tuple[Tensor, Tensor]:
        batch, _, _, height, width = z.shape
        indices = relations.boundary_to_groups.to(z.device)
        if b.shape[1] == 0 or indices.numel() == 0:
            return z, b
        left = z.index_select(1, indices[:, 0])
        right = z.index_select(1, indices[:, 1])
        fused = torch.cat([left, right, b], dim=2)
        flat = fused.reshape(batch * fused.shape[1], fused.shape[2], height, width)
        boundary_delta = self.boundary_update(flat).reshape(batch, fused.shape[1], b.shape[2], height, width)
        group_delta = self.group_update(flat).reshape(batch, fused.shape[1], z.shape[2], height, width)
        z_updates: list[Tensor] = []
        for boundary_index in range(fused.shape[1]):
            left_index = int(indices[boundary_index, 0].item())
            right_index = int(indices[boundary_index, 1].item())
            delta = group_delta[:, boundary_index] * 0.5
            update = torch.zeros_like(z)
            update[:, left_index] = delta
            update[:, right_index] = update[:, right_index] + delta
            z_updates.append(update)
        updated_z = z + torch.stack(z_updates, dim=0).sum(dim=0)
        return updated_z, b + boundary_delta
