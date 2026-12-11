from __future__ import annotations

import torch

from src.codec.models.types import GroupedLatentState
from src.diffusion.process.targets import apply_structured_residual, structured_condition_from_codec_state, structured_residual_from_codec_states


def test_structured_residual_round_trip_reconstructs_z_and_b() -> None:
    lr_state = GroupedLatentState(
        z=torch.randn(2, 3, 4, 8, 8),
        b=torch.randn(2, 2, 5, 8, 8),
        m=torch.randn(2, 3, 6),
        output_size=(16, 16),
    )
    hr_state = GroupedLatentState(
        z=lr_state.z + 0.25,
        b=lr_state.b - 0.5,
        m=lr_state.m + 0.75,
        output_size=lr_state.output_size,
    )
    residual = structured_residual_from_codec_states(hr_state, lr_state)
    reconstructed = apply_structured_residual(lr_state, residual)
    assert torch.allclose(reconstructed.z, hr_state.z)
    assert torch.allclose(reconstructed.b, hr_state.b)
    assert torch.allclose(reconstructed.m, lr_state.m)


def test_structured_condition_preserves_state_metadata() -> None:
    state = GroupedLatentState(
        z=torch.randn(1, 3, 4, 8, 8),
        b=torch.randn(1, 2, 5, 8, 8),
        m=torch.randn(1, 3, 6),
        output_size=(16, 16),
    )
    condition = structured_condition_from_codec_state(state, scale=4)
    assert condition.output_size == (16, 16)
    assert condition.scale == 4
    assert torch.allclose(condition.z, state.z)
    assert torch.allclose(condition.b, state.b)
    assert torch.allclose(condition.m, state.m)
