from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor


@dataclass(frozen=True)
class SpectralGroup:
    index: int
    start: int
    end: int
    weight: Tensor | None = None
    is_global: bool = False

    @property
    def length(self) -> int:
        return int(self.end - self.start)

    def overlaps(self, other: "SpectralGroup") -> bool:
        return max(self.start, other.start) < min(self.end, other.end)


@dataclass(frozen=True)
class GroupLevelMetadata:
    level: int
    name: Literal["fine", "medium", "coarse"]
    bands: int
    groups: tuple[SpectralGroup, ...]
    width: int | str
    overlap: int

    @property
    def num_groups(self) -> int:
        return len(self.groups)

    @property
    def max_width(self) -> int:
        if not self.groups:
            return 0
        return max(group.length for group in self.groups)

    @property
    def has_global_group(self) -> bool:
        return any(group.is_global for group in self.groups)

    def coverage_counts(self, device: torch.device | None = None) -> Tensor:
        counts = torch.zeros(self.bands, dtype=torch.float32, device=device)
        for group in self.groups:
            counts[group.start:group.end] += 1.0
        return counts
