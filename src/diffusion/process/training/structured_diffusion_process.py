from __future__ import annotations

from torch import Tensor

from src.diffusion.process.targets import StructuredLatentState
from src.diffusion.schedulers.scheduler import DiffusionScheduler, SchedulerStepOutput


class StructuredDiffusionProcess:
    def __init__(self, betas: Tensor):
        self.scheduler = DiffusionScheduler(betas)

    @property
    def num_train_timesteps(self) -> int:
        return self.scheduler.num_train_timesteps

    def sample_timesteps(self, batch_size: int, device):
        return self.scheduler.sample_timesteps(batch_size, device)

    def q_sample(self, x_start: StructuredLatentState, timesteps, noise: StructuredLatentState | None = None) -> StructuredLatentState:
        return self.scheduler.q_sample(x_start, timesteps, noise=noise)

    def compute_training_target(self, x_start: StructuredLatentState, noise: StructuredLatentState, timesteps, parameterization: str = "v_prediction") -> StructuredLatentState:
        return self.scheduler.compute_training_target(x_start, noise, timesteps, parameterization=parameterization)

    def predict_x0_from_v(self, x_t: StructuredLatentState, v: StructuredLatentState, timesteps) -> StructuredLatentState:
        return self.scheduler.predict_x0_from_v(x_t, v, timesteps)

    def predict_eps_from_v(self, x_t: StructuredLatentState, v: StructuredLatentState, timesteps) -> StructuredLatentState:
        return self.scheduler.predict_epsilon_from_v(x_t, v, timesteps)

    def convert_model_output(self, model_output: StructuredLatentState, sample: StructuredLatentState, timesteps, parameterization: str = "v_prediction") -> SchedulerStepOutput:
        return self.scheduler.convert_model_output(model_output, sample, timesteps, parameterization=parameterization)

    def compute_snr(self, timesteps, reference=None):
        return self.scheduler.compute_snr(timesteps, reference=reference)
