from __future__ import annotations

import torch
from torch import Tensor, nn

from src.diffusion.denoiser.sr3_structured.unet_blocks import Downsample, ResnetBlock, SelfAttention2d, Swish, Upsample


class StructuredConditionalUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_channels: int,
        time_dim: int,
        channel_mults: list[int] | tuple[int, ...] = (1, 2, 4),
        res_blocks: int = 2,
        norm_groups: int = 8,
        dropout: float = 0.0,
        use_affine_level: bool = True,
        attention_heads: int = 1,
    ):
        super().__init__()
        self.input_proj = nn.Conv2d(int(in_channels), int(base_channels), kernel_size=3, padding=1)
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        channels = int(base_channels)
        skip_channels: list[int] = []
        for level, mult in enumerate(channel_mults):
            level_channels = int(base_channels * mult)
            blocks = nn.ModuleList()
            for _ in range(int(res_blocks)):
                block = ResnetBlock(channels, level_channels, time_dim, dropout=dropout, norm_groups=norm_groups, use_affine_level=use_affine_level)
                blocks.append(block)
                channels = level_channels
                skip_channels.append(channels)
            self.down_blocks.append(blocks)
            if level != len(channel_mults) - 1:
                self.downsamples.append(Downsample(channels))
        self.mid_block1 = ResnetBlock(channels, channels, time_dim, dropout=dropout, norm_groups=norm_groups, use_affine_level=use_affine_level)
        self.mid_attn = SelfAttention2d(channels, heads=attention_heads)
        self.mid_block2 = ResnetBlock(channels, channels, time_dim, dropout=dropout, norm_groups=norm_groups, use_affine_level=use_affine_level)
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mults))):
            level_channels = int(base_channels * mult)
            blocks = nn.ModuleList()
            for _ in range(int(res_blocks)):
                skip = skip_channels.pop()
                block = ResnetBlock(channels + skip, level_channels, time_dim, dropout=dropout, norm_groups=norm_groups, use_affine_level=use_affine_level)
                blocks.append(block)
                channels = level_channels
            self.up_blocks.append(blocks)
            if level != 0:
                self.upsamples.append(Upsample(channels))
        self.output = nn.Sequential(
            nn.GroupNorm(num_groups=max(1, min(norm_groups, channels)), num_channels=channels),
            Swish(),
            nn.Conv2d(channels, int(out_channels), kernel_size=3, padding=1),
        )

    def forward(self, x: Tensor, time_emb: Tensor) -> Tensor:
        h = self.input_proj(x)
        skips: list[Tensor] = []
        for level, blocks in enumerate(self.down_blocks):
            for block in blocks:
                h = block(h, time_emb)
                skips.append(h)
            if level < len(self.downsamples):
                h = self.downsamples[level](h)
        h = self.mid_block1(h, time_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, time_emb)
        upsample_index = 0
        for level, blocks in enumerate(self.up_blocks):
            for block in blocks:
                skip = skips.pop()
                if h.shape[-2:] != skip.shape[-2:]:
                    h = nn.functional.interpolate(h, size=skip.shape[-2:], mode="nearest")
                h = torch.cat([h, skip], dim=1)
                h = block(h, time_emb)
            if level < len(self.upsamples):
                h = self.upsamples[upsample_index](h)
                upsample_index += 1
        return self.output(h)
