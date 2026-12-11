from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from src.codec.grouping.metadata.group import GroupLevelMetadata
from src.codec.grouping.overlap.windows import DEFAULT_GROUP_CONFIGS, build_level_metadata, normalize_dataset_name


@dataclass(frozen=True)
class GroupRelationState:
    adjacency: Tensor
    overlap_adjacency: Tensor
    group_centers: Tensor
    group_spans: Tensor
    boundary_to_groups: Tensor
    boundary_group_weights: Tensor

    def to(self, *args: Any, **kwargs: Any) -> "GroupRelationState":
        return GroupRelationState(
            adjacency=self.adjacency.to(*args, **kwargs),
            overlap_adjacency=self.overlap_adjacency.to(*args, **kwargs),
            group_centers=self.group_centers.to(*args, **kwargs),
            group_spans=self.group_spans.to(*args, **kwargs),
            boundary_to_groups=self.boundary_to_groups.to(*args, **kwargs),
            boundary_group_weights=self.boundary_group_weights.to(*args, **kwargs),
        )

    def clone(self) -> "GroupRelationState":
        return GroupRelationState(
            adjacency=self.adjacency.clone(),
            overlap_adjacency=self.overlap_adjacency.clone(),
            group_centers=self.group_centers.clone(),
            group_spans=self.group_spans.clone(),
            boundary_to_groups=self.boundary_to_groups.clone(),
            boundary_group_weights=self.boundary_group_weights.clone(),
        )


@dataclass(frozen=True)
class BoundaryRegion:
    index: int
    left_group_index: int
    right_group_index: int
    start: int
    end: int

    @property
    def length(self) -> int:
        return int(self.end - self.start)


@dataclass(frozen=True)
class RelationalGroupMetadata:
    dataset_name: str
    bands: int
    groups: GroupLevelMetadata
    boundaries: tuple[BoundaryRegion, ...]
    relations: GroupRelationState

    @property
    def num_groups(self) -> int:
        return self.groups.num_groups

    @property
    def num_boundaries(self) -> int:
        return len(self.boundaries)

    @property
    def max_boundary_width(self) -> int:
        if not self.boundaries:
            return 0
        return max(boundary.length for boundary in self.boundaries)


def build_boundary_regions(level_meta: GroupLevelMetadata) -> tuple[BoundaryRegion, ...]:
    boundaries: list[BoundaryRegion] = []
    regions_by_pair: dict[tuple[int, int], tuple[int, int]] = {}
    for left_index, left in enumerate(level_meta.groups):
        if left.is_global:
            continue
        for right in level_meta.groups[left_index + 1 :]:
            if right.is_global:
                continue
            start = max(left.start, right.start)
            end = min(left.end, right.end)
            if start >= end:
                continue
            regions_by_pair[(left.index, right.index)] = (start, end)
    for index, ((left_index, right_index), (start, end)) in enumerate(sorted(regions_by_pair.items())):
        boundaries.append(BoundaryRegion(index=index, left_group_index=left_index, right_group_index=right_index, start=start, end=end))
    return tuple(boundaries)


def build_group_relation_state(level_meta: GroupLevelMetadata, boundaries: tuple[BoundaryRegion, ...]) -> GroupRelationState:
    group_count = level_meta.num_groups
    adjacency = torch.eye(group_count, dtype=torch.float32)
    overlap_adjacency = torch.eye(group_count, dtype=torch.float32)
    group_centers = torch.zeros((group_count,), dtype=torch.float32)
    group_spans = torch.zeros((group_count, 2), dtype=torch.float32)
    bands = float(max(level_meta.bands, 1))
    for group in level_meta.groups:
        center = 0.5 * float(group.start + group.end)
        group_centers[group.index] = center / bands
        group_spans[group.index, 0] = float(group.start) / bands
        group_spans[group.index, 1] = float(group.end) / bands
    for left in level_meta.groups:
        if left.is_global:
            continue
        for right in level_meta.groups:
            if right.is_global or left.index == right.index:
                continue
            if left.overlaps(right):
                adjacency[left.index, right.index] = 1.0
                overlap_adjacency[left.index, right.index] = 1.0
                continue
            gap = min(abs(left.end - right.start), abs(right.end - left.start))
            adjacency[left.index, right.index] = 1.0 / float(1 + max(gap, 0))
    if boundaries:
        boundary_to_groups = torch.zeros((len(boundaries), 2), dtype=torch.long)
        boundary_group_weights = torch.full((len(boundaries), 2), 0.5, dtype=torch.float32)
        for boundary in boundaries:
            boundary_to_groups[boundary.index, 0] = int(boundary.left_group_index)
            boundary_to_groups[boundary.index, 1] = int(boundary.right_group_index)
    else:
        boundary_to_groups = torch.zeros((1, 2), dtype=torch.long)
        boundary_group_weights = torch.zeros((1, 2), dtype=torch.float32)
    return GroupRelationState(
        adjacency=adjacency,
        overlap_adjacency=overlap_adjacency,
        group_centers=group_centers,
        group_spans=group_spans,
        boundary_to_groups=boundary_to_groups,
        boundary_group_weights=boundary_group_weights,
    )


def build_relational_group_config(dataset_name: str, bands: int | None = None, cfg: dict[str, Any] | None = None) -> RelationalGroupMetadata:
    normalized = normalize_dataset_name(dataset_name)
    base = DEFAULT_GROUP_CONFIGS.get(normalized, {})
    merged: dict[str, Any] = {**base, **(cfg or {})}
    num_bands = int(bands or merged.get("bands", 0))
    if num_bands <= 0:
        raise ValueError("bands must be provided for unknown datasets")
    fine_cfg = (
        merged["fine"]
        if "fine" in merged
        else ({"width": merged["width"], "overlap": merged.get("overlap", 0)} if "width" in merged else {"width": 8, "overlap": 2})
    )
    fine = build_level_metadata(0, "fine", num_bands, fine_cfg)
    boundaries = build_boundary_regions(fine)
    relations = build_group_relation_state(fine, boundaries)
    return RelationalGroupMetadata(
        dataset_name=dataset_name,
        bands=num_bands,
        groups=fine,
        boundaries=boundaries,
        relations=relations,
    )
