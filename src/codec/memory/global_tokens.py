from __future__ import annotations

import torch
from torch import Tensor, nn


class GlobalMemoryInitializer(nn.Module):
    def __init__(
        self,
        z_channels: int,
        boundary_channels: int,
        token_count: int,
        memory_channels: int,
        num_heads: int = 4,
        use_boundary_context: bool = True,
    ):
        super().__init__()
        self.token_count = int(token_count)
        self.memory_channels = int(memory_channels)
        self.use_boundary_context = bool(use_boundary_context)
        self.tokens = nn.Parameter(torch.randn(1, self.token_count, self.memory_channels) * 0.02)
        self.z_proj = nn.Linear(int(z_channels), self.memory_channels)
        self.b_proj = nn.Linear(int(boundary_channels), self.memory_channels) if self.use_boundary_context else None
        self.attn = nn.MultiheadAttention(self.memory_channels, num_heads=max(1, min(num_heads, self.memory_channels)), batch_first=True)
        self.norm = nn.LayerNorm(self.memory_channels)

    def forward(self, z: Tensor, b: Tensor) -> Tensor:
        batch = z.shape[0]
        contexts = [self.z_proj(z.mean(dim=(-1, -2)))]
        if self.b_proj is not None:
            contexts.append(self.b_proj(b.mean(dim=(-1, -2))))
        context = torch.cat(contexts, dim=1)
        tokens = self.tokens.expand(batch, -1, -1)
        updated, _ = self.attn(tokens, context, context, need_weights=False)
        return self.norm(tokens + updated)


class GlobalMemoryRefiner(nn.Module):
    def __init__(self, z_channels: int, boundary_channels: int, memory_channels: int, num_heads: int = 4, use_boundary_context: bool = True):
        super().__init__()
        self.use_boundary_context = bool(use_boundary_context)
        self.z_proj = nn.Linear(int(z_channels), int(memory_channels))
        self.b_proj = nn.Linear(int(boundary_channels), int(memory_channels)) if self.use_boundary_context else None
        self.self_attn = nn.MultiheadAttention(int(memory_channels), num_heads=max(1, min(num_heads, int(memory_channels))), batch_first=True)
        self.cross_attn = nn.MultiheadAttention(int(memory_channels), num_heads=max(1, min(num_heads, int(memory_channels))), batch_first=True)
        self.norm1 = nn.LayerNorm(int(memory_channels))
        self.norm2 = nn.LayerNorm(int(memory_channels))

    def forward(self, memory: Tensor, z: Tensor, b: Tensor) -> Tensor:
        contexts = [self.z_proj(z.mean(dim=(-1, -2)))]
        if self.b_proj is not None:
            contexts.append(self.b_proj(b.mean(dim=(-1, -2))))
        context = torch.cat(contexts, dim=1)
        self_update, _ = self.self_attn(memory, memory, memory, need_weights=False)
        memory = self.norm1(memory + self_update)
        cross_update, _ = self.cross_attn(memory, context, context, need_weights=False)
        return self.norm2(memory + cross_update)
