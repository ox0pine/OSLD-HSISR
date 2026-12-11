from __future__ import annotations

from src.codec.models.relational_grouped_latent_codec import RelationalGroupedLatentCodec


def build_codec_model(config: dict) -> RelationalGroupedLatentCodec:
    name = str(config.get("name", "relational_grouped_latent_codec"))
    supported = {
        "relational_grouped_latent_codec",
        "relational_grouped_codec",
        "rogue_codec",
    }
    if name not in supported:
        raise ValueError(f"Unsupported codec model: {name}")
    return RelationalGroupedLatentCodec(config)
