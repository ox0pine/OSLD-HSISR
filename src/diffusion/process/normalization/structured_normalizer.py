from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from src.diffusion.process.targets import StructuredLatentState


@dataclass
class StructuredNormalizerConfig:
    enabled: bool = True
    granularity_z: str = "per_group"
    granularity_b: str = "per_boundary"
    subtract_mean: bool = True
    epsilon: float = 1.0e-6


class StructuredResidualNormalizer:
    def __init__(self, config: StructuredNormalizerConfig | None = None):
        self.config = config or StructuredNormalizerConfig()
        self._fitted = False
        self._z_sum: Tensor | None = None
        self._z_sq_sum: Tensor | None = None
        self._z_count: float = 0.0
        self._b_sum: Tensor | None = None
        self._b_sq_sum: Tensor | None = None
        self._b_count: float = 0.0
        self.z_mean: Tensor | None = None
        self.z_std: Tensor | None = None
        self.b_mean: Tensor | None = None
        self.b_std: Tensor | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any] | None, subtract_mean: bool = True) -> "StructuredResidualNormalizer":
        cfg = config or {}
        granularity = cfg.get("granularity", {})
        return cls(
            StructuredNormalizerConfig(
                enabled=bool(cfg.get("enabled", True)),
                granularity_z=str(granularity.get("z", cfg.get("granularity_z", "per_group"))),
                granularity_b=str(granularity.get("b", cfg.get("granularity_b", "per_boundary"))),
                subtract_mean=bool(cfg.get("subtract_mean", subtract_mean)),
                epsilon=float(cfg.get("epsilon", 1.0e-6)),
            )
        )

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def fitted(self) -> bool:
        return self._fitted or not self.enabled

    def _reduce_dims(self, tensor: Tensor, granularity: str) -> tuple[Tensor, float]:
        if granularity == "global":
            reduced = tensor.sum(dim=(0, 1, 2, 3, 4), keepdim=True)
            count = float(tensor.numel())
            return reduced.view(1, 1, 1, 1, 1), count
        if granularity in {"per_group", "per_boundary"}:
            reduced = tensor.sum(dim=(0, 3, 4), keepdim=True)
            count = float(tensor.shape[0] * tensor.shape[3] * tensor.shape[4])
            return reduced, count
        raise ValueError(f"Unsupported granularity: {granularity}")

    def update(self, state: StructuredLatentState) -> None:
        if not self.enabled:
            self._fitted = True
            return
        z_sum, z_count = self._reduce_dims(state.z, self.config.granularity_z)
        z_sq_sum, _ = self._reduce_dims(state.z.square(), self.config.granularity_z)
        b_sum, b_count = self._reduce_dims(state.b, self.config.granularity_b)
        b_sq_sum, _ = self._reduce_dims(state.b.square(), self.config.granularity_b)
        self._z_sum = z_sum if self._z_sum is None else self._z_sum + z_sum
        self._z_sq_sum = z_sq_sum if self._z_sq_sum is None else self._z_sq_sum + z_sq_sum
        self._z_count += z_count
        self._b_sum = b_sum if self._b_sum is None else self._b_sum + b_sum
        self._b_sq_sum = b_sq_sum if self._b_sq_sum is None else self._b_sq_sum + b_sq_sum
        self._b_count += b_count

    def finalize(self) -> None:
        if not self.enabled:
            self._fitted = True
            return
        if self._z_sum is None or self._b_sum is None or self._z_count <= 0.0 or self._b_count <= 0.0:
            raise RuntimeError("Cannot finalize normalizer before update()")
        self.z_mean = self._z_sum / self._z_count
        self.b_mean = self._b_sum / self._b_count
        z_var = self._z_sq_sum / self._z_count - self.z_mean.square()
        b_var = self._b_sq_sum / self._b_count - self.b_mean.square()
        self.z_std = torch.sqrt(torch.clamp(z_var, min=0.0) + self.config.epsilon)
        self.b_std = torch.sqrt(torch.clamp(b_var, min=0.0) + self.config.epsilon)
        self._fitted = True

    def normalize(self, state: StructuredLatentState) -> StructuredLatentState:
        if not self.enabled:
            return state
        if not self.fitted or self.z_std is None or self.b_std is None or self.z_mean is None or self.b_mean is None:
            raise RuntimeError("Normalizer must be finalized before normalize()")
        z_center = self.z_mean if self.config.subtract_mean else torch.zeros_like(self.z_mean)
        b_center = self.b_mean if self.config.subtract_mean else torch.zeros_like(self.b_mean)
        return StructuredLatentState(z=(state.z - z_center) / self.z_std, b=(state.b - b_center) / self.b_std)

    def denormalize(self, state: StructuredLatentState) -> StructuredLatentState:
        if not self.enabled:
            return state
        if not self.fitted or self.z_std is None or self.b_std is None or self.z_mean is None or self.b_mean is None:
            raise RuntimeError("Normalizer must be finalized before denormalize()")
        z_center = self.z_mean if self.config.subtract_mean else torch.zeros_like(self.z_mean)
        b_center = self.b_mean if self.config.subtract_mean else torch.zeros_like(self.b_mean)
        return StructuredLatentState(z=state.z * self.z_std + z_center, b=state.b * self.b_std + b_center)

    def export_state(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "granularity_z": self.config.granularity_z,
            "granularity_b": self.config.granularity_b,
            "subtract_mean": self.config.subtract_mean,
            "epsilon": self.config.epsilon,
            "fitted": self.fitted,
            "z_mean": self.z_mean,
            "z_std": self.z_std,
            "b_mean": self.b_mean,
            "b_std": self.b_std,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any] | None) -> "StructuredResidualNormalizer":
        payload = state or {}
        normalizer = cls(
            StructuredNormalizerConfig(
                enabled=bool(payload.get("enabled", False)),
                granularity_z=str(payload.get("granularity_z", "per_group")),
                granularity_b=str(payload.get("granularity_b", "per_boundary")),
                subtract_mean=bool(payload.get("subtract_mean", True)),
                epsilon=float(payload.get("epsilon", 1.0e-6)),
            )
        )
        normalizer.z_mean = payload.get("z_mean")
        normalizer.z_std = payload.get("z_std")
        normalizer.b_mean = payload.get("b_mean")
        normalizer.b_std = payload.get("b_std")
        normalizer._fitted = bool(payload.get("fitted", normalizer.z_std is not None and normalizer.b_std is not None))
        return normalizer

    def clone_for_condition_scale(self) -> "StructuredResidualNormalizer":
        clone = StructuredResidualNormalizer(
            StructuredNormalizerConfig(
                enabled=self.enabled,
                granularity_z=self.config.granularity_z,
                granularity_b=self.config.granularity_b,
                subtract_mean=False,
                epsilon=self.config.epsilon,
            )
        )
        clone.z_mean = torch.zeros_like(self.z_mean) if self.z_mean is not None else None
        clone.b_mean = torch.zeros_like(self.b_mean) if self.b_mean is not None else None
        clone.z_std = self.z_std.clone() if self.z_std is not None else None
        clone.b_std = self.b_std.clone() if self.b_std is not None else None
        clone._fitted = self.fitted
        return clone
