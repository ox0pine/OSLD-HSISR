from __future__ import annotations

from typing import Any

from src.diffusion.samplers.ddim.sampler import StructuredDDIMSampler
from src.diffusion.schedulers.scheduler import DiffusionScheduler


def build_sampler(config: dict[str, Any] | None, scheduler: DiffusionScheduler, parameterization: str = "v_prediction"):
    cfg = config or {}
    name = str(cfg.get("sampler", "ddim")).lower()
    if name != "ddim":
        raise ValueError(f"Unsupported sampler: {name} (only 'ddim' is supported)")
    return StructuredDDIMSampler(scheduler, parameterization=parameterization)
