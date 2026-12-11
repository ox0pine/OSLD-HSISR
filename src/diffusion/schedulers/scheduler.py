from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from src.diffusion.process.targets import StructuredLatentState, randn_like_structured_state


@dataclass(frozen=True)
class SchedulerStepOutput:
    sample: StructuredLatentState
    x0_pred: StructuredLatentState
    eps_pred: StructuredLatentState


class DiffusionScheduler:
    def __init__(self, betas: Tensor):
        if betas.ndim != 1:
            raise ValueError(f"betas must be 1D, got {tuple(betas.shape)}")
        if len(betas) == 0:
            raise ValueError("betas must be non-empty")
        self.betas = betas.float()
        self.num_train_timesteps = int(betas.shape[0])
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.alpha_bars_prev = torch.cat([torch.ones(1, dtype=self.alpha_bars.dtype), self.alpha_bars[:-1]], dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)
        self.sqrt_recip_alpha_bars = torch.sqrt(1.0 / self.alpha_bars)
        self.sqrt_recipm1_alpha_bars = torch.sqrt(torch.clamp(1.0 / self.alpha_bars - 1.0, min=0.0))
        self.posterior_variance = self.betas * (1.0 - self.alpha_bars_prev) / torch.clamp(1.0 - self.alpha_bars, min=1.0e-12)

    def to(self, device: torch.device | str) -> "DiffusionScheduler":
        return DiffusionScheduler(self.betas.to(device))

    def sample_timesteps(self, batch_size: int, device: torch.device | str) -> Tensor:
        return torch.randint(0, self.num_train_timesteps, (int(batch_size),), device=device, dtype=torch.long)

    def _extract(self, values: Tensor, timesteps: Tensor, reference: Tensor) -> Tensor:
        coeff = values.to(device=reference.device, dtype=reference.dtype)[timesteps]
        return coeff.view(reference.shape[0], *([1] * (reference.ndim - 1)))

    def _apply(self, values: Tensor, timesteps: Tensor, state: StructuredLatentState) -> StructuredLatentState:
        return StructuredLatentState(
            z=self._extract(values, timesteps, state.z),
            b=self._extract(values, timesteps, state.b),
        )

    def q_sample(self, x_start: StructuredLatentState, timesteps: Tensor, noise: StructuredLatentState | None = None) -> StructuredLatentState:
        if noise is None:
            noise = randn_like_structured_state(x_start)
        sqrt_alpha_bar = self._apply(self.sqrt_alpha_bars, timesteps, x_start)
        sqrt_one_minus = self._apply(self.sqrt_one_minus_alpha_bars, timesteps, x_start)
        return sqrt_alpha_bar * x_start + sqrt_one_minus * noise

    def predict_x0_from_epsilon(self, x_t: StructuredLatentState, epsilon: StructuredLatentState, timesteps: Tensor) -> StructuredLatentState:
        sqrt_recip_alpha_bar = self._apply(self.sqrt_recip_alpha_bars, timesteps, x_t)
        sqrt_recipm1_alpha_bar = self._apply(self.sqrt_recipm1_alpha_bars, timesteps, x_t)
        return sqrt_recip_alpha_bar * x_t - sqrt_recipm1_alpha_bar * epsilon

    def predict_epsilon_from_x0(self, x_t: StructuredLatentState, x0: StructuredLatentState, timesteps: Tensor) -> StructuredLatentState:
        sqrt_alpha_bar = self._apply(self.sqrt_alpha_bars, timesteps, x_t)
        sqrt_one_minus = self._apply(self.sqrt_one_minus_alpha_bars, timesteps, x_t)
        return (x_t - sqrt_alpha_bar * x0) / sqrt_one_minus

    def predict_v_from_x0_and_epsilon(self, x0: StructuredLatentState, epsilon: StructuredLatentState, timesteps: Tensor) -> StructuredLatentState:
        sqrt_alpha_bar = self._apply(self.sqrt_alpha_bars, timesteps, x0)
        sqrt_one_minus = self._apply(self.sqrt_one_minus_alpha_bars, timesteps, x0)
        return sqrt_alpha_bar * epsilon - sqrt_one_minus * x0

    def predict_x0_from_v(self, x_t: StructuredLatentState, v: StructuredLatentState, timesteps: Tensor) -> StructuredLatentState:
        sqrt_alpha_bar = self._apply(self.sqrt_alpha_bars, timesteps, x_t)
        sqrt_one_minus = self._apply(self.sqrt_one_minus_alpha_bars, timesteps, x_t)
        return sqrt_alpha_bar * x_t - sqrt_one_minus * v

    def predict_epsilon_from_v(self, x_t: StructuredLatentState, v: StructuredLatentState, timesteps: Tensor) -> StructuredLatentState:
        sqrt_alpha_bar = self._apply(self.sqrt_alpha_bars, timesteps, x_t)
        sqrt_one_minus = self._apply(self.sqrt_one_minus_alpha_bars, timesteps, x_t)
        return sqrt_one_minus * x_t + sqrt_alpha_bar * v

    def compute_training_target(self, x_start: StructuredLatentState, noise: StructuredLatentState, timesteps: Tensor, parameterization: str = "v_prediction") -> StructuredLatentState:
        mode = str(parameterization).lower()
        if mode == "epsilon":
            return noise
        if mode == "x0":
            return x_start
        if mode == "v_prediction":
            return self.predict_v_from_x0_and_epsilon(x_start, noise, timesteps)
        raise ValueError(f"Unsupported parameterization: {parameterization}")

    def convert_model_output(self, model_output: StructuredLatentState, sample: StructuredLatentState, timesteps: Tensor, parameterization: str = "v_prediction") -> SchedulerStepOutput:
        mode = str(parameterization).lower()
        if mode == "epsilon":
            eps_pred = model_output
            x0_pred = self.predict_x0_from_epsilon(sample, model_output, timesteps)
        elif mode == "x0":
            x0_pred = model_output
            eps_pred = self.predict_epsilon_from_x0(sample, model_output, timesteps)
        elif mode == "v_prediction":
            x0_pred = self.predict_x0_from_v(sample, model_output, timesteps)
            eps_pred = self.predict_epsilon_from_v(sample, model_output, timesteps)
        else:
            raise ValueError(f"Unsupported parameterization: {parameterization}")
        return SchedulerStepOutput(sample=sample, x0_pred=x0_pred, eps_pred=eps_pred)

    def compute_snr(self, timesteps: Tensor, reference: Tensor | None = None) -> Tensor:
        alpha_bars = self.alpha_bars.to(device=timesteps.device)
        values = alpha_bars[timesteps] / torch.clamp(1.0 - alpha_bars[timesteps], min=1.0e-12)
        if reference is None:
            return values
        return values.to(device=reference.device, dtype=reference.dtype)

    def build_inference_timesteps(self, num_steps: int, device: torch.device | str, spacing: str = "leading") -> Tensor:
        """Build nonterminal DDIM source timesteps for ``num_steps`` transitions.

        ``num_steps`` is both the per-sample denoiser NFE and the number of
        DDIM state transitions.  Timestep zero is reserved for the sole
        terminal target and must never be returned as a model-input timestep.
        """
        steps = int(num_steps)
        if steps <= 0:
            raise ValueError("num_steps must be positive")
        max_steps = self.num_train_timesteps - 1
        if max_steps <= 0:
            raise ValueError("DDIM inference requires at least two training timesteps")
        if steps > max_steps:
            raise ValueError(
                f"num_steps={steps} exceeds the {max_steps} nonterminal DDIM source timesteps available"
            )
        spacing = str(spacing).lower()
        if spacing not in {"leading", "linspace", "cosine"}:
            raise ValueError(f"Unsupported spacing: {spacing}")
        # cosine currently falls back to evenly-spaced timesteps.  Build K+1
        # nodes and drop the terminal zero so the sampler performs exactly K
        # strict source->target transitions, ending once at zero.
        values = torch.linspace(self.num_train_timesteps - 1, 0, steps + 1, device=device)
        sources = values.round().long()[:-1]
        if sources.numel() != steps or bool((sources <= 0).any()):
            raise RuntimeError("DDIM inference schedule must contain exactly K positive source timesteps")
        if sources.numel() > 1 and bool((sources[:-1] <= sources[1:]).any()):
            raise RuntimeError("DDIM inference source timesteps must be strictly decreasing")
        return sources

    def ddim_step(
        self,
        sample: StructuredLatentState,
        model_output: StructuredLatentState,
        timesteps: Tensor,
        next_timesteps: Tensor,
        parameterization: str = "v_prediction",
        eta: float = 0.0,
    ) -> SchedulerStepOutput:
        converted = self.convert_model_output(model_output, sample, timesteps, parameterization=parameterization)
        x0_pred = converted.x0_pred
        eps_pred = converted.eps_pred
        alpha_bar_t = self._apply(self.alpha_bars, timesteps, sample)
        alpha_bar_next = self._apply(self.alpha_bars, next_timesteps.clamp_min(0), sample)
        sigma = eta * torch.sqrt(torch.clamp((1.0 - alpha_bar_next.z) / torch.clamp(1.0 - alpha_bar_t.z, min=1.0e-12) * (1.0 - alpha_bar_t.z / torch.clamp(alpha_bar_next.z, min=1.0e-12)), min=0.0))
        sigma_b = eta * torch.sqrt(torch.clamp((1.0 - alpha_bar_next.b) / torch.clamp(1.0 - alpha_bar_t.b, min=1.0e-12) * (1.0 - alpha_bar_t.b / torch.clamp(alpha_bar_next.b, min=1.0e-12)), min=0.0))
        noise = randn_like_structured_state(sample)
        pred_dir = StructuredLatentState(
            z=torch.sqrt(torch.clamp(1.0 - alpha_bar_next.z - sigma.square(), min=0.0)) * eps_pred.z,
            b=torch.sqrt(torch.clamp(1.0 - alpha_bar_next.b - sigma_b.square(), min=0.0)) * eps_pred.b,
        )
        next_sample = StructuredLatentState(
            z=torch.sqrt(alpha_bar_next.z) * x0_pred.z + pred_dir.z + sigma * noise.z,
            b=torch.sqrt(alpha_bar_next.b) * x0_pred.b + pred_dir.b + sigma_b * noise.b,
        )
        return SchedulerStepOutput(sample=next_sample, x0_pred=x0_pred, eps_pred=eps_pred)

    def ddpm_step(self, sample: StructuredLatentState, model_output: StructuredLatentState, timesteps: Tensor, parameterization: str = "v_prediction") -> SchedulerStepOutput:
        converted = self.convert_model_output(model_output, sample, timesteps, parameterization=parameterization)
        x0_pred = converted.x0_pred
        eps_pred = converted.eps_pred
        alpha_t = self._apply(self.alphas, timesteps, sample)
        alpha_bar_t = self._apply(self.alpha_bars, timesteps, sample)
        beta_t = self._apply(self.betas, timesteps, sample)
        noise = randn_like_structured_state(sample)
        mean = StructuredLatentState(
            z=(sample.z - beta_t.z / torch.sqrt(torch.clamp(1.0 - alpha_bar_t.z, min=1.0e-12)) * eps_pred.z) / torch.sqrt(alpha_t.z),
            b=(sample.b - beta_t.b / torch.sqrt(torch.clamp(1.0 - alpha_bar_t.b, min=1.0e-12)) * eps_pred.b) / torch.sqrt(alpha_t.b),
        )
        variance = self._apply(self.posterior_variance, timesteps, sample)
        mask = (timesteps > 0).view(-1, 1, 1, 1, 1).to(sample.z.dtype)
        next_sample = StructuredLatentState(
            z=mean.z + mask * torch.sqrt(torch.clamp(variance.z, min=0.0)) * noise.z,
            b=mean.b + mask * torch.sqrt(torch.clamp(variance.b, min=0.0)) * noise.b,
        )
        return SchedulerStepOutput(sample=next_sample, x0_pred=x0_pred, eps_pred=eps_pred)
