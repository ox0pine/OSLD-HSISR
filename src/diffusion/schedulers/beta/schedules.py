from __future__ import annotations

import torch


def linear_beta_schedule(num_train_timesteps: int, beta_start: float = 1.0e-4, beta_end: float = 0.02) -> torch.Tensor:
    if int(num_train_timesteps) <= 0:
        raise ValueError("num_train_timesteps must be positive")
    return torch.linspace(float(beta_start), float(beta_end), int(num_train_timesteps), dtype=torch.float32)
