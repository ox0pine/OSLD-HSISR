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


@dataclass(frozen=True)
class TeacherSamplingResult:
    initial: StructuredLatentState
    x0_prediction: StructuredLatentState
    timesteps: list[int]
    denoiser_calls: int


def build_initial_state(
    shape_like: StructuredLatentState,
    *,
    init_mode: str = "zero_normalized",
    init_noise_scale: float = 0.0,
) -> StructuredLatentState:
    validate_structured_state(shape_like, name="shape_like")
    mode = str(init_mode).lower()
    if mode == "zero_normalized":
        return zeros_like_structured_state(shape_like)
    if mode in {"gaussian", "small_noise_normalized"}:
        return float(init_noise_scale) * randn_like_structured_state(shape_like)
    raise ValueError(f"Unsupported init_mode: {init_mode}")


@torch.no_grad()
def run_ddim_teacher(
    model,
    condition: StructuredCondition,
    shape_like: StructuredLatentState,
    scheduler: DiffusionScheduler,
    *,
    parameterization: str,
    num_steps: int = 5,
    eta: float = 0.0,
    spacing: str = "leading",
    init_mode: str = "zero_normalized",
    init_noise_scale: float = 0.0,
) -> TeacherSamplingResult:
    validate_condition(condition)
    validate_structured_state(shape_like, name="shape_like")
    timesteps = scheduler.build_inference_timesteps(int(num_steps), device=shape_like.device, spacing=spacing)
    sample = build_initial_state(shape_like, init_mode=init_mode, init_noise_scale=init_noise_scale)
    initial = sample.detach().clone()
    previous_x0: StructuredLatentState | None = None
    for index, timestep in enumerate(timesteps):
        t = torch.full((sample.z.shape[0],), int(timestep.item()), device=sample.device, dtype=torch.long)
        model_output = model(sample, condition, t)
        next_t = timesteps[index + 1] if index + 1 < len(timesteps) else torch.tensor(0, device=t.device, dtype=torch.long)
        next_timesteps = torch.full_like(t, int(next_t.item()))
        step = scheduler.ddim_step(
            sample,
            model_output,
            t,
            next_timesteps,
            parameterization=parameterization,
            eta=float(eta),
        )
        sample = step.sample.detach()
        previous_x0 = step.x0_pred.detach()
    timestep_values = [int(value.item()) for value in timesteps]
    return TeacherSamplingResult(
        initial=initial,
        x0_prediction=previous_x0 if previous_x0 is not None else sample.detach().clone(),
        timesteps=timestep_values,
        denoiser_calls=len(timestep_values),
    )
