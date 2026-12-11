from __future__ import annotations

import torch

from src.codec.decoder.merge import merge_grouped_spectral_patches
from src.codec.grouping import build_overlapping_groups
from src.codec.grouping.metadata.relation import build_relational_group_config
from src.codec.grouping.overlap import extract_grouped_spectral_patches


def test_overlapping_groups_cover_all_bands():
    groups = build_overlapping_groups(50, 10, 2)
    counts = torch.zeros(50)
    for group in groups:
        counts[group.start:group.end] += 1
    assert torch.all(counts > 0)
    assert groups[0].start == 0
    assert groups[-1].end == 50


def test_relational_group_metadata_has_expected_overlap_pairs():
    metadata = build_relational_group_config("Houston2018", 50)
    assert metadata.num_boundaries > 0
    assert metadata.relations.boundary_to_groups.shape[0] == metadata.num_boundaries
    assert torch.allclose(metadata.relations.boundary_group_weights.sum(dim=1), torch.ones(metadata.num_boundaries))


def test_group_extract_and_overlap_merge_round_trip_for_constant_bands():
    metadata = build_relational_group_config("Houston2018", 50)
    x = torch.arange(50, dtype=torch.float32).view(1, 50, 1, 1).expand(1, 50, 4, 4)
    grouped, mask = extract_grouped_spectral_patches(x, metadata.groups)
    merged = merge_grouped_spectral_patches(grouped, metadata.groups)
    assert grouped.shape[:2] == (1, metadata.groups.num_groups)
    assert mask.shape == (metadata.groups.num_groups, metadata.groups.max_width)
    assert torch.allclose(merged, x)
