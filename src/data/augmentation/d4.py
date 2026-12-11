from __future__ import annotations

from collections.abc import Sequence

import torch

D4_TRANSFORM_COUNT = 8


def apply_d4_transform(tensor: torch.Tensor, transform_index: int) -> torch.Tensor:
    if transform_index < 0 or transform_index >= D4_TRANSFORM_COUNT:
        raise ValueError(f"transform_index must be in [0, {D4_TRANSFORM_COUNT - 1}], got {transform_index}")
    rotations = transform_index % 4
    transformed = torch.rot90(tensor, k=rotations, dims=(-2, -1))
    if transform_index >= 4:
        transformed = torch.flip(transformed, dims=(-1,))
    return transformed.contiguous()


class D4Augmentation:
    def __init__(self, enabled: bool = False, mode: str = "virtual_d4"):
        self.enabled = bool(enabled)
        self.mode = str(mode).lower()
        if self.enabled and self.mode not in {"random_d4", "virtual_d4"}:
            raise ValueError(f"Unsupported augmentation mode: {mode}")

    @classmethod
    def from_config(cls, config: dict | None) -> "D4Augmentation":
        if not config:
            return cls(enabled=False)
        return cls(
            enabled=bool(config.get("enabled", False)),
            mode=str(config.get("mode", "virtual_d4")),
        )

    @property
    def is_virtual(self) -> bool:
        return self.enabled and self.mode == "virtual_d4"

    @property
    def transform_count(self) -> int:
        return D4_TRANSFORM_COUNT if self.enabled else 1

    def resolve_transform_index(self, index: int | None = None) -> int:
        if not self.enabled:
            return 0
        if self.mode == "virtual_d4":
            if index is None:
                raise ValueError("Virtual D4 augmentation requires an explicit transform index")
            return index % D4_TRANSFORM_COUNT
        if index is None:
            return int(torch.randint(0, D4_TRANSFORM_COUNT, (1,)).item())
        return index % D4_TRANSFORM_COUNT

    def apply(self, tensor: torch.Tensor, transform_index: int | None = None) -> torch.Tensor:
        if not self.enabled:
            return tensor
        return apply_d4_transform(tensor, self.resolve_transform_index(transform_index))

    def apply_to_many(self, tensors: Sequence[torch.Tensor], transform_index: int | None = None) -> tuple[torch.Tensor, ...]:
        if not self.enabled:
            return tuple(tensors)
        resolved_index = self.resolve_transform_index(transform_index)
        return tuple(apply_d4_transform(tensor, resolved_index) for tensor in tensors)
