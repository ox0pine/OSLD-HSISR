from __future__ import annotations

import torch
from torch import Tensor

from src.codec.grouping.metadata.group import GroupLevelMetadata


def extract_grouped_spectral_patches(x: Tensor, level_meta: GroupLevelMetadata) -> tuple[Tensor, Tensor]:
    if x.ndim != 4:
        raise ValueError(f"Expected BCHW tensor, got shape {tuple(x.shape)}")
    batch, bands, height, width = x.shape
    if bands != level_meta.bands:
        raise ValueError(f"Expected {level_meta.bands} bands, got {bands}")
    max_width = level_meta.max_width
    grouped = x.new_zeros((batch, level_meta.num_groups, max_width, height, width))
    mask = torch.zeros((level_meta.num_groups, max_width), dtype=torch.bool, device=x.device)
    for group in level_meta.groups:
        length = group.length
        grouped[:, group.index, :length] = x[:, group.start:group.end]
        mask[group.index, :length] = True
    return grouped, mask
