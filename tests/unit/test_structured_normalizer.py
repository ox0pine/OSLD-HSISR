from __future__ import annotations

import torch

from src.diffusion.process.normalization import StructuredResidualNormalizer
from src.diffusion.process.targets import StructuredLatentState


def test_structured_normalizer_round_trip() -> None:
    normalizer = StructuredResidualNormalizer.from_config(
        {
            "enabled": True,
            "granularity": {"z": "per_group", "b": "per_boundary"},
            "epsilon": 1.0e-6,
        }
    )
    state = StructuredLatentState(
        z=torch.randn(2, 3, 4, 8, 8),
        b=torch.randn(2, 2, 5, 8, 8),
    )
    normalizer.update(state)
    normalizer.finalize()
    normalized = normalizer.normalize(state)
    reconstructed = normalizer.denormalize(normalized)
    assert torch.allclose(reconstructed.z, state.z, atol=1e-5)
    assert torch.allclose(reconstructed.b, state.b, atol=1e-5)
