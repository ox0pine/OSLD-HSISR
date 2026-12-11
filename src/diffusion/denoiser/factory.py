from __future__ import annotations

from typing import Any

from src.codec.grouping.metadata.relation import RelationalGroupMetadata
from src.diffusion.denoiser.sr3_structured import SR3StructuredGroupUNetDenoiser


def build_diffusion_model(config: dict[str, Any], metadata: RelationalGroupMetadata):
    name = str(config.get("name", "structured_residual_diffusion")).lower()
    architecture = str(config.get("denoiser", {}).get("architecture", "sr3_structured_z_b_unet")).lower()
    if name not in {"structured_residual_diffusion", "latent_diffusion"}:
        raise ValueError(f"Unsupported diffusion model: {name}")
    if architecture not in {"sr3_structured_z_b_unet", "sr3_structured_group_unet"}:
        raise ValueError(f"Unsupported denoiser architecture: {architecture}")
    denoiser_cfg = {
        **config.get("denoiser", {}),
        "latent": config.get("latent", {}),
        "timestep_embedding": config.get("timestep_embedding", {}),
        "memory_conditioning": config.get("memory_conditioning", config.get("denoiser", {}).get("memory_conditioning", {})),
    }
    return SR3StructuredGroupUNetDenoiser(denoiser_cfg, metadata)
