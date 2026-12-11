from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import Tensor


@dataclass
class GroupedLatentState:
    z: Tensor
    b: Tensor
    m: Tensor
    output_size: tuple[int, int] | None = None

    def map(self, fn: Callable[[Tensor], Tensor]) -> "GroupedLatentState":
        return GroupedLatentState(
            z=fn(self.z),
            b=fn(self.b),
            m=fn(self.m),
            output_size=self.output_size,
        )

    def map2(self, other: "GroupedLatentState", fn: Callable[[Tensor, Tensor], Tensor]) -> "GroupedLatentState":
        return GroupedLatentState(
            z=fn(self.z, other.z),
            b=fn(self.b, other.b),
            m=fn(self.m, other.m),
            output_size=self.output_size,
        )

    def to(self, *args: Any, **kwargs: Any) -> "GroupedLatentState":
        return GroupedLatentState(
            z=self.z.to(*args, **kwargs),
            b=self.b.to(*args, **kwargs),
            m=self.m.to(*args, **kwargs),
            output_size=self.output_size,
        )

    def detach(self) -> "GroupedLatentState":
        return GroupedLatentState(
            z=self.z.detach(),
            b=self.b.detach(),
            m=self.m.detach(),
            output_size=self.output_size,
        )

    def clone(self) -> "GroupedLatentState":
        return GroupedLatentState(
            z=self.z.clone(),
            b=self.b.clone(),
            m=self.m.clone(),
            output_size=self.output_size,
        )

    @property
    def device(self) -> torch.device:
        return self.z.device

    @property
    def dtype(self) -> torch.dtype:
        return self.z.dtype

    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "z": tuple(self.z.shape),
            "b": tuple(self.b.shape),
            "m": tuple(self.m.shape),
        }

    def _binary(self, other: "GroupedLatentState | Tensor | float | int", op: Callable[[Tensor, Any], Tensor]) -> "GroupedLatentState":
        if isinstance(other, GroupedLatentState):
            return self.map2(other, op)
        return self.map(lambda value: op(value, other))

    def __add__(self, other: "GroupedLatentState | Tensor | float | int") -> "GroupedLatentState":
        return self._binary(other, torch.add)

    def __sub__(self, other: "GroupedLatentState | Tensor | float | int") -> "GroupedLatentState":
        return self._binary(other, torch.sub)

    def __mul__(self, other: "GroupedLatentState | Tensor | float | int") -> "GroupedLatentState":
        return self._binary(other, torch.mul)

    def __rmul__(self, other: "Tensor | float | int") -> "GroupedLatentState":
        return self.__mul__(other)

    def __truediv__(self, other: "GroupedLatentState | Tensor | float | int") -> "GroupedLatentState":
        return self._binary(other, torch.div)


@dataclass
class ReconstructionComponents:
    fine: Tensor
    medium: Tensor
    coarse: Tensor

    def items(self) -> tuple[tuple[str, Tensor], tuple[str, Tensor], tuple[str, Tensor]]:
        return (("fine", self.fine), ("medium", self.medium), ("coarse", self.coarse))

    def to(self, *args: Any, **kwargs: Any) -> "ReconstructionComponents":
        return ReconstructionComponents(
            fine=self.fine.to(*args, **kwargs),
            medium=self.medium.to(*args, **kwargs),
            coarse=self.coarse.to(*args, **kwargs),
        )

    def sum(self) -> Tensor:
        return self.fine + self.medium + self.coarse


@dataclass
class CodecOutput:
    reconstruction: Tensor
    latents: GroupedLatentState
    aux: dict[str, Any]
    components: ReconstructionComponents | None = None


def zeros_like_state(reference: GroupedLatentState) -> GroupedLatentState:
    return reference.map(torch.zeros_like)


def randn_like_state(reference: GroupedLatentState) -> GroupedLatentState:
    return reference.map(torch.randn_like)


def state_mean(state: GroupedLatentState) -> Tensor:
    values = [state.z.mean(), state.b.mean(), state.m.mean()]
    return torch.stack(values).mean()
