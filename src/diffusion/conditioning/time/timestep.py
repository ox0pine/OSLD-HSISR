from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, dim: int = 128, hidden_dim: int = 512, max_period: int = 10000):
        super().__init__()
        self.dim = int(dim)
        self.max_period = int(max_period)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), self.dim),
        )

    def forward(self, timesteps: Tensor) -> Tensor:
        timesteps = timesteps.float()
        half = self.dim // 2
        exponent = -math.log(float(self.max_period)) * torch.arange(half, device=timesteps.device, dtype=timesteps.dtype) / max(half, 1)
        freqs = torch.exp(exponent)
        args = timesteps[:, None] * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return self.mlp(embedding)
