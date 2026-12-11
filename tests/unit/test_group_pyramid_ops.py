from __future__ import annotations

import torch

from src.codec.grouping.metadata.relation import build_relational_group_config


def test_relational_group_metadata_has_boundaries_and_adjacency():
    metadata = build_relational_group_config("Houston2018", 50)
    assert metadata.num_groups == metadata.groups.num_groups
    assert metadata.relations.adjacency.shape == (metadata.num_groups, metadata.num_groups)
    assert metadata.relations.group_centers.shape[0] == metadata.num_groups
    assert metadata.num_boundaries > 0
    assert metadata.relations.boundary_to_groups.shape[0] == metadata.num_boundaries


def test_relational_group_metadata_weights_are_normalized():
    metadata = build_relational_group_config("Pavia_Centre", 102)
    weights = metadata.relations.boundary_group_weights
    if metadata.num_boundaries > 0:
        assert torch.allclose(weights.sum(dim=1), torch.ones(metadata.num_boundaries), atol=1e-6)
