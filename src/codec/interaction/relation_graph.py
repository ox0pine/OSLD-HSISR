from __future__ import annotations

import torch
from torch import Tensor, nn

from src.codec.grouping.metadata.relation import GroupRelationState
from src.codec.memory.global_tokens import GlobalMemoryRefiner


class GroupRelationBlock(nn.Module):
    def __init__(
        self,
        z_channels: int,
        boundary_channels: int,
        memory_channels: int,
        use_boundary_context: bool = True,
        use_memory_context: bool = True,
    ):
        super().__init__()
        self.use_boundary_context = bool(use_boundary_context)
        self.use_memory_context = bool(use_memory_context)
        hidden_channels = max(int(z_channels), int(memory_channels))
        self.group_norm = nn.LayerNorm(int(z_channels))
        group_input_channels = int(z_channels) * 2
        if self.use_boundary_context:
            group_input_channels += int(boundary_channels)
        if self.use_memory_context:
            group_input_channels += int(memory_channels)
        self.group_proj = nn.Sequential(
            nn.Linear(group_input_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, int(z_channels)),
        )
        self.boundary_proj = None
        if self.use_boundary_context:
            boundary_input_channels = int(boundary_channels) + int(z_channels) * 2
            if self.use_memory_context:
                boundary_input_channels += int(memory_channels)
            self.boundary_proj = nn.Sequential(
                nn.Linear(boundary_input_channels, hidden_channels),
                nn.SiLU(),
                nn.Linear(hidden_channels, int(boundary_channels)),
            )
        self.memory_refiner = (
            GlobalMemoryRefiner(z_channels, boundary_channels, memory_channels, use_boundary_context=self.use_boundary_context)
            if self.use_memory_context
            else None
        )

    @staticmethod
    def _weighted_boundary_context(b: Tensor, relations: GroupRelationState, group_count: int) -> Tensor:
        batch, boundary_count, channels = b.shape[0], b.shape[1], b.shape[2]
        pooled = b.mean(dim=(-1, -2))
        context = pooled.new_zeros((batch, group_count, channels))
        weights = relations.boundary_group_weights.to(b.device, b.dtype)
        indices = relations.boundary_to_groups.to(b.device)
        for boundary_index in range(boundary_count):
            for slot in range(indices.shape[1]):
                group_index = int(indices[boundary_index, slot].item())
                context[:, group_index] += pooled[:, boundary_index] * weights[boundary_index, slot]
        return context

    def forward(self, z: Tensor, b: Tensor, memory: Tensor, relations: GroupRelationState) -> tuple[Tensor, Tensor, Tensor]:
        batch, group_count, _, _, _ = z.shape
        pooled_z = z.mean(dim=(-1, -2))
        adjacency = relations.adjacency.to(z.device, z.dtype).unsqueeze(0).expand(batch, -1, -1)
        adjacency = adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        neighbor_z = torch.bmm(adjacency, pooled_z)
        group_contexts = [self.group_norm(pooled_z), neighbor_z]
        if self.use_boundary_context:
            group_contexts.append(self._weighted_boundary_context(b, relations, group_count))
        if self.use_memory_context:
            group_contexts.append(memory.mean(dim=1, keepdim=True).expand(-1, group_count, -1))
        group_delta = self.group_proj(torch.cat(group_contexts, dim=-1))
        z = z + group_delta.unsqueeze(-1).unsqueeze(-1)

        if self.boundary_proj is not None:
            boundary_pooled = b.mean(dim=(-1, -2))
            left = pooled_z.index_select(1, relations.boundary_to_groups[:, 0].to(z.device))
            right = pooled_z.index_select(1, relations.boundary_to_groups[:, 1].to(z.device))
            boundary_contexts = [boundary_pooled, left, right]
            if self.use_memory_context:
                boundary_contexts.append(memory.mean(dim=1, keepdim=True).expand(-1, boundary_pooled.shape[1], -1))
            boundary_delta = self.boundary_proj(torch.cat(boundary_contexts, dim=-1))
            b = b + boundary_delta.unsqueeze(-1).unsqueeze(-1)

        if self.memory_refiner is not None:
            memory = self.memory_refiner(memory, z, b)
        return z, b, memory
