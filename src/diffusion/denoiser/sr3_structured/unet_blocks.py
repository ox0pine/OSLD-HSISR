from __future__ import annotations

import torch
from torch import Tensor, nn


class Swish(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(x)


class FeatureWiseAffine(nn.Module):
    def __init__(self, channels: int, time_dim: int, use_affine_level: bool = True):
        super().__init__()
        self.use_affine_level = bool(use_affine_level)
        out_dim = int(channels) * 2 if self.use_affine_level else int(channels)
        self.linear = nn.Sequential(Swish(), nn.Linear(int(time_dim), out_dim))

    def forward(self, x: Tensor, time_emb: Tensor) -> Tensor:
        params = self.linear(time_emb).view(x.shape[0], -1, 1, 1)
        if self.use_affine_level:
            scale, shift = params.chunk(2, dim=1)
            return x * (1.0 + scale) + shift
        return x + params


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int, dropout: float = 0.0, norm_groups: int = 8, use_affine_level: bool = True):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=max(1, min(norm_groups, in_channels)), num_channels=in_channels)
        self.act1 = Swish()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_affine = FeatureWiseAffine(out_channels, time_dim, use_affine_level=use_affine_level)
        self.norm2 = nn.GroupNorm(num_groups=max(1, min(norm_groups, out_channels)), num_channels=out_channels)
        self.act2 = Swish()
        self.dropout = nn.Dropout(float(dropout))
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: Tensor, time_emb: Tensor) -> Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.time_affine(h, time_emb)
        h = self.conv2(self.dropout(self.act2(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    def __init__(self, channels: int, heads: int = 1):
        super().__init__()
        self.heads = int(heads)
        self.norm = nn.GroupNorm(num_groups=max(1, min(channels, 8)), num_channels=channels)
        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        h = self.norm(x).reshape(batch, channels, height * width)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        head_channels = channels // self.heads
        q = q.reshape(batch, self.heads, head_channels, height * width)
        k = k.reshape(batch, self.heads, head_channels, height * width)
        v = v.reshape(batch, self.heads, head_channels, height * width)
        attn = torch.softmax(torch.einsum("bhcn,bhcm->bhnm", q, k) / max(head_channels, 1) ** 0.5, dim=-1)
        out = torch.einsum("bhnm,bhcm->bhcn", attn, v).reshape(batch, channels, height * width)
        out = self.proj(out).reshape(batch, channels, height, width)
        return x + out


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.op(torch.nn.functional.interpolate(x, scale_factor=2.0, mode="nearest"))
