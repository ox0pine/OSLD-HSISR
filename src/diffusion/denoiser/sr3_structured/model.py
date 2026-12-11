from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from src.codec.grouping.metadata.relation import RelationalGroupMetadata
from src.diffusion.conditioning.time import SinusoidalTimestepEmbedding
from src.diffusion.denoiser.sr3_structured.ops import flatten_grouped_tensor, unflatten_grouped_tensor
from src.diffusion.denoiser.sr3_structured.unet import StructuredConditionalUNet
from src.diffusion.process.targets import StructuredCondition, StructuredLatentState, validate_condition, validate_structured_state


class SR3StructuredGroupUNetDenoiser(nn.Module):
    def __init__(self, config: dict[str, Any], metadata: RelationalGroupMetadata):
        super().__init__()
        latent_cfg = config.get("latent", {})
        self.group_count = int(metadata.num_groups)
        self.boundary_count = int(metadata.relations.boundary_to_groups.shape[0])
        self.z_channels = int(latent_cfg.get("z_channels", latent_cfg.get("channels", 8)))
        self.b_channels = int(latent_cfg.get("boundary_channels", 8))
        self.m_channels = int(latent_cfg.get("memory_channels", self.z_channels))
        memory_cfg = config.get("memory_conditioning", {})
        self.use_memory_conditioned_timestep = bool(memory_cfg.get("enabled", True))
        self.use_boundary_branch = bool(config.get("use_boundary_branch", True))
        time_cfg = config.get("timestep_embedding", {})
        self.time_dim = int(time_cfg.get("dim", config.get("time_dim", 128)))
        self.timestep_embedding = SinusoidalTimestepEmbedding(
            dim=self.time_dim,
            hidden_dim=int(time_cfg.get("hidden_dim", max(self.time_dim * 4, 128))),
            max_period=int(time_cfg.get("max_period", 10000)),
        )
        memory_hidden = int(config.get("memory_hidden_dim", self.time_dim))
        self.memory_condition = nn.Sequential(
            nn.Linear(self.m_channels, memory_hidden),
            nn.SiLU(),
            nn.Linear(memory_hidden, self.time_dim),
        )
        inner_channels = int(config.get("inner_channel", config.get("hidden_channels", 128)))
        self.z_input = nn.Conv2d(self.group_count * self.z_channels * 2, inner_channels, kernel_size=1)
        self.b_input = nn.Conv2d(self.boundary_count * self.b_channels * 2, inner_channels, kernel_size=1)
        channel_mults = tuple(config.get("channel_mults", [1, 2, 4]))
        res_blocks = int(config.get("res_blocks", 2))
        norm_groups = int(config.get("norm_groups", max(1, min(8, inner_channels))))
        dropout = float(config.get("dropout", 0.0))
        attention_heads = int(config.get("attention_heads", 1))
        self.unet = StructuredConditionalUNet(
            in_channels=inner_channels * 2,
            out_channels=inner_channels * 2,
            base_channels=inner_channels,
            time_dim=self.time_dim,
            channel_mults=channel_mults,
            res_blocks=res_blocks,
            norm_groups=norm_groups,
            dropout=dropout,
            use_affine_level=bool(config.get("use_affine_level", True)),
            attention_heads=attention_heads,
        )
        self.z_output = nn.Conv2d(inner_channels, self.group_count * self.z_channels, kernel_size=1)
        self.b_output = nn.Conv2d(inner_channels, self.boundary_count * self.b_channels, kernel_size=1)

    def _time_embedding(self, timesteps: Tensor, condition: StructuredCondition) -> Tensor:
        time_emb = self.timestep_embedding(timesteps)
        if self.use_memory_conditioned_timestep:
            time_emb = time_emb + self.memory_condition(condition.m.mean(dim=1))
        return time_emb

    def forward(
        self,
        noisy_state: StructuredLatentState,
        condition: StructuredCondition,
        timesteps: Tensor,
    ) -> StructuredLatentState:
        validate_structured_state(noisy_state, name="noisy_state")
        validate_condition(condition, name="condition")
        time_emb = self._time_embedding(timesteps, condition)
        z_hidden = self.z_input(flatten_grouped_tensor(torch.cat([noisy_state.z, condition.z], dim=2)))
        if self.use_boundary_branch:
            b_hidden = self.b_input(flatten_grouped_tensor(torch.cat([noisy_state.b, condition.b], dim=2)))
        else:
            b_hidden = torch.zeros_like(z_hidden)
        hidden = self.unet(torch.cat([z_hidden, b_hidden], dim=1), time_emb)
        z_hidden_out, b_hidden_out = hidden.chunk(2, dim=1)
        z_pred = unflatten_grouped_tensor(self.z_output(z_hidden_out), self.group_count, self.z_channels, tensor_name="z_pred")
        if self.use_boundary_branch:
            b_pred = unflatten_grouped_tensor(self.b_output(b_hidden_out), self.boundary_count, self.b_channels, tensor_name="b_pred")
        else:
            b_pred = torch.zeros_like(noisy_state.b)
        return StructuredLatentState(z=z_pred, b=b_pred)
