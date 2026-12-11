from __future__ import annotations

from src.codec.models import GroupedLatentState, RelationalGroupedLatentCodec
from src.diffusion.process.normalization import StructuredResidualNormalizer
from src.diffusion.process.targets import StructuredLatentState, apply_structured_residual


def reconstruct_sr_from_residual(
    codec: RelationalGroupedLatentCodec,
    lr_state: GroupedLatentState,
    residual: StructuredLatentState,
    normalizer: StructuredResidualNormalizer | None = None,
):
    if normalizer is not None:
        residual = normalizer.denormalize(residual)
    sr_state = apply_structured_residual(lr_state, residual)
    return codec.decode(sr_state)
