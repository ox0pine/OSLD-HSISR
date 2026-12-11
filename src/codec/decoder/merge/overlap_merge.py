from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from src.codec.grouping.metadata.group import GroupLevelMetadata


def merge_grouped_spectral_patches(grouped: Tensor, level_meta: GroupLevelMetadata, num_bands: int | None = None) -> Tensor:
    if grouped.ndim != 5:
        raise ValueError(f"Expected B,G,C,H,W grouped tensor, got {tuple(grouped.shape)}")
    batch, groups, channels, height, width = grouped.shape
    if groups != level_meta.num_groups:
        raise ValueError(f"Expected {level_meta.num_groups} groups, got {groups}")
    bands = int(num_bands or level_meta.bands)
    output = grouped.new_zeros((batch, bands, height, width))
    counts = grouped.new_zeros((bands, 1, 1))
    for group in level_meta.groups:
        length = group.length
        if length > channels:
            raise ValueError(f"Grouped tensor has {channels} channels but group {group.index} requires {length}")
        output[:, group.start:group.end] += grouped[:, group.index, :length]
        counts[group.start:group.end] += 1.0
    return output / counts.clamp_min(1.0).unsqueeze(0)


def overlap_consistency_loss(group_predictions: Tensor, level_meta: GroupLevelMetadata) -> Tensor:
    losses: list[Tensor] = []
    for left_index, left in enumerate(level_meta.groups):
        for right in level_meta.groups[left_index + 1:]:
            start = max(left.start, right.start)
            end = min(left.end, right.end)
            if start >= end:
                continue
            left_slice = group_predictions[:, left.index, start - left.start:end - left.start]
            right_slice = group_predictions[:, right.index, start - right.start:end - right.start]
            losses.append(F.l1_loss(left_slice, right_slice))
    if not losses:
        return group_predictions.sum() * 0.0
    return torch.stack(losses).mean()
