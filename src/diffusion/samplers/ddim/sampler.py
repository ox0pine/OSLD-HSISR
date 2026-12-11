from __future__ import annotations

from dataclasses import dataclass

import torch

from src.diffusion.process.targets import (
    StructuredCondition,
    StructuredLatentState,
    randn_like_structured_state,
    validate_condition,
    validate_structured_state,
    zeros_like_structured_state,
)
from src.diffusion.schedulers.scheduler import DiffusionScheduler


@dataclass
class SamplerOutput:
    sample: StructuredLatentState
    x0_prediction: StructuredLatentState
    trajectory: list[StructuredLatentState] | None = None
    timesteps: list[int] | None = None
    step_count: int | None = None
    denoiser_calls: int | None = None


class StructuredDDIMSampler:
    def __init__(self, scheduler: DiffusionScheduler, parameterization: str = "v_prediction"):
        self.scheduler = scheduler
        self.parameterization = str(parameterization)

    def _init_state(self, shape_like: StructuredLatentState, init_mode: str = "zero_normalized", init_noise_scale: float = 0.0) -> StructuredLatentState:
        mode = str(init_mode).lower()
        if mode == "zero_normalized":
            return zeros_like_structured_state(shape_like)
        if mode in {"small_noise_normalized", "gaussian"}:
            return float(init_noise_scale) * randn_like_structured_state(shape_like)
        raise ValueError(f"Unsupported init_mode: {init_mode}")

    @torch.no_grad()
    def sample(
        self,
        model,
        condition: StructuredCondition,
        shape_like: StructuredLatentState,
        *,
        num_steps: int = 5,
        eta: float = 0.0,
        spacing: str = "leading",
        init_mode: str = "zero_normalized",
        init_noise_scale: float = 0.0,
        return_trajectory: bool = False,
    ) -> SamplerOutput:
        validate_condition(condition)
        validate_structured_state(shape_like)
        timesteps = self.scheduler.build_inference_timesteps(num_steps, device=shape_like.device, spacing=spacing)
        sample = self._init_state(shape_like, init_mode=init_mode, init_noise_scale=init_noise_scale)
        previous_x0: StructuredLatentState | None = None
        trajectory: list[StructuredLatentState] | None = [] if return_trajectory else None
        for index, timestep in enumerate(timesteps):
            t = torch.full((sample.z.shape[0],), int(timestep.item()), device=sample.device, dtype=torch.long)
            model_output = model(sample, condition, t)
            next_t = timesteps[index + 1] if index + 1 < len(timesteps) else torch.tensor(0, device=t.device, dtype=torch.long)
            next_timesteps = torch.full_like(t, int(next_t.item()))
            step = self.scheduler.ddim_step(sample, model_output, t, next_timesteps, parameterization=self.parameterization, eta=eta)
            sample = step.sample
            previous_x0 = step.x0_pred.detach()
            if trajectory is not None:
                trajectory.append(sample.clone())
        timestep_values = [int(value.item()) for value in timesteps]
        return SamplerOutput(
            sample=sample,
            x0_prediction=previous_x0 if previous_x0 is not None else sample,
            trajectory=trajectory,
            timesteps=timestep_values,
            step_count=len(timestep_values),
            denoiser_calls=len(timestep_values),
        )
