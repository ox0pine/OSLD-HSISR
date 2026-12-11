from __future__ import annotations

SUPPORTED_SCALES = (4, 8)


def normalize_scale(scale: int | str) -> int:
    value = str(scale).lower().removeprefix("x")
    normalized = int(value)
    if normalized not in SUPPORTED_SCALES:
        raise ValueError(f"Unsupported scale: {scale}")
    return normalized


def lr_key_from_scale(scale: int | str) -> str:
    return f"lrx{normalize_scale(scale)}"
