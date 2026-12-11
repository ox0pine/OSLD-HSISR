from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import Tensor

from src.codec.models.types import GroupedLatentState


@dataclass
class StructuredLatentState:
    z: Tensor
    b: Tensor

    def map(self, fn: Callable[[Tensor], Tensor]) -> "StructuredLatentState":
        return StructuredLatentState(z=fn(self.z), b=fn(self.b))

    def map2(self, other: "StructuredLatentState", fn: Callable[[Tensor, Tensor], Tensor]) -> "StructuredLatentState":
        return StructuredLatentState(z=fn(self.z, other.z), b=fn(self.b, other.b))

    def to(self, *args: Any, **kwargs: Any) -> "StructuredLatentState":
        return StructuredLatentState(z=self.z.to(*args, **kwargs), b=self.b.to(*args, **kwargs))

    def detach(self) -> "StructuredLatentState":
        return StructuredLatentState(z=self.z.detach(), b=self.b.detach())

    def clone(self) -> "StructuredLatentState":
        return StructuredLatentState(z=self.z.clone(), b=self.b.clone())

    @property
    def device(self) -> torch.device:
        return self.z.device

    @property
    def dtype(self) -> torch.dtype:
        return self.z.dtype

    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {"z": tuple(self.z.shape), "b": tuple(self.b.shape)}

    def _binary(self, other: "StructuredLatentState | Tensor | float | int", op: Callable[[Tensor, Any], Tensor]) -> "StructuredLatentState":
        if isinstance(other, StructuredLatentState):
            return self.map2(other, op)
        return self.map(lambda value: op(value, other))

    def __add__(self, other: "StructuredLatentState | Tensor | float | int") -> "StructuredLatentState":
        return self._binary(other, torch.add)

    def __sub__(self, other: "StructuredLatentState | Tensor | float | int") -> "StructuredLatentState":
        return self._binary(other, torch.sub)

    def __mul__(self, other: "StructuredLatentState | Tensor | float | int") -> "StructuredLatentState":
        return self._binary(other, torch.mul)

    def __rmul__(self, other: "Tensor | float | int") -> "StructuredLatentState":
        return self.__mul__(other)

    def __truediv__(self, other: "StructuredLatentState | Tensor | float | int") -> "StructuredLatentState":
        return self._binary(other, torch.div)


@dataclass
class StructuredCondition:
    z: Tensor
    b: Tensor
    m: Tensor
    output_size: tuple[int, int] | None = None
    scale: int | None = None

    def to(self, *args: Any, **kwargs: Any) -> "StructuredCondition":
        return StructuredCondition(
            z=self.z.to(*args, **kwargs),
            b=self.b.to(*args, **kwargs),
            m=self.m.to(*args, **kwargs),
            output_size=self.output_size,
            scale=self.scale,
        )

    def detach(self) -> "StructuredCondition":
        return StructuredCondition(
            z=self.z.detach(),
            b=self.b.detach(),
            m=self.m.detach(),
            output_size=self.output_size,
            scale=self.scale,
        )

    def clone(self) -> "StructuredCondition":
        return StructuredCondition(
            z=self.z.clone(),
            b=self.b.clone(),
            m=self.m.clone(),
            output_size=self.output_size,
            scale=self.scale,
        )

    def null_like(self) -> "StructuredCondition":
        return StructuredCondition(
            z=torch.zeros_like(self.z),
            b=torch.zeros_like(self.b),
            m=torch.zeros_like(self.m),
            output_size=self.output_size,
            scale=self.scale,
        )


@dataclass
class StructuredPrediction:
    prediction: StructuredLatentState
    hidden: Tensor | None = None


def validate_structured_state(state: StructuredLatentState, name: str = "state") -> StructuredLatentState:
    if state.z.ndim != 5:
        raise ValueError(f"{name}.z must have 5 dims, got {tuple(state.z.shape)}")
    if state.b.ndim != 5:
        raise ValueError(f"{name}.b must have 5 dims, got {tuple(state.b.shape)}")
    if state.z.shape[0] != state.b.shape[0]:
        raise ValueError(f"{name} batch mismatch: {tuple(state.z.shape)} vs {tuple(state.b.shape)}")
    if state.z.shape[-2:] != state.b.shape[-2:]:
        raise ValueError(f"{name} spatial mismatch: {tuple(state.z.shape)} vs {tuple(state.b.shape)}")
    return state


def validate_condition(condition: StructuredCondition, name: str = "condition") -> StructuredCondition:
    validate_structured_state(StructuredLatentState(condition.z, condition.b), name=name)
    if condition.m.ndim != 3:
        raise ValueError(f"{name}.m must have 3 dims, got {tuple(condition.m.shape)}")
    if condition.m.shape[0] != condition.z.shape[0]:
        raise ValueError(f"{name} batch mismatch between m and z: {tuple(condition.m.shape)} vs {tuple(condition.z.shape)}")
    return condition


def zeros_like_structured_state(reference: StructuredLatentState) -> StructuredLatentState:
    return reference.map(torch.zeros_like)


def randn_like_structured_state(reference: StructuredLatentState) -> StructuredLatentState:
    return reference.map(torch.randn_like)


def structured_mean(state: StructuredLatentState) -> Tensor:
    return torch.stack([state.z.mean(), state.b.mean()]).mean()


def structured_condition_from_codec_state(state: GroupedLatentState, scale: int | None = None) -> StructuredCondition:
    return StructuredCondition(
        z=state.z,
        b=state.b,
        m=state.m,
        output_size=state.output_size,
        scale=scale,
    )


def structured_residual_from_codec_states(hr_state: GroupedLatentState, lr_state: GroupedLatentState) -> StructuredLatentState:
    return StructuredLatentState(z=hr_state.z - lr_state.z, b=hr_state.b - lr_state.b)


def apply_structured_residual(lr_state: GroupedLatentState, residual: StructuredLatentState) -> GroupedLatentState:
    validate_structured_state(residual, name="residual")
    return GroupedLatentState(
        z=lr_state.z + residual.z,
        b=lr_state.b + residual.b,
        m=lr_state.m,
        output_size=lr_state.output_size,
    )
