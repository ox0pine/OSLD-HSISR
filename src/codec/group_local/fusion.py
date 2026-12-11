from __future__ import annotations

import torch
from torch import Tensor, nn

from src.codec.grouping.metadata.group import GroupLevelMetadata


def build_group_feature_tensor(metadata: GroupLevelMetadata) -> Tensor:
    num_groups = metadata.num_groups
    denom_group = max(1, num_groups - 1)
    denom_bands = max(1, metadata.bands - 1)
    features: list[list[float]] = []
    for group in metadata.groups:
        start = int(group.start)
        end = int(group.end)
        width = max(1, end - start)
        left_overlap = 0
        right_overlap = 0
        if group.index > 0:
            previous = metadata.groups[group.index - 1]
            left_overlap = max(0, int(previous.end) - start)
        if group.index + 1 < metadata.num_groups:
            following = metadata.groups[group.index + 1]
            right_overlap = max(0, end - int(following.start))
        center = 0.5 * float(start + end - 1)
        features.append([
            float(group.index) / float(denom_group),
            float(start) / float(denom_bands),
            float(end - 1) / float(denom_bands),
            center / float(denom_bands),
            float(left_overlap) / float(width),
            float(right_overlap) / float(width),
            float(width) / float(metadata.bands),
        ])
    return torch.tensor(features, dtype=torch.float32)


class ResidualGroupFusionBlock(nn.Module):
    def __init__(self, latent_channels: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        latent_channels = int(latent_channels)
        self.norm = nn.GroupNorm(1, latent_channels)
        self.mixer = nn.Sequential(
            nn.Conv1d(latent_channels, latent_channels, kernel_size=int(kernel_size), padding=int(kernel_size) // 2),
            nn.GELU(),
            nn.Conv1d(latent_channels, latent_channels, kernel_size=1),
        )
        nn.init.zeros_(self.mixer[-1].weight)
        nn.init.zeros_(self.mixer[-1].bias)

    def forward(
        self,
        x: Tensor,
        *,
        batch_size: int | None = None,
        spatial_size: int | None = None,
        dynamic_summary: Tensor | None = None,
    ) -> Tensor:
        del batch_size, spatial_size, dynamic_summary
        return x + self.mixer(self.norm(x))


class RelationGatedGroupFusionBlock(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        group_feature_tensor: Tensor,
        relation_hidden_dim: int = 32,
        dynamic_gating_enabled: bool = False,
        dynamic_hidden_dim: int = 32,
    ):
        super().__init__()
        if group_feature_tensor.ndim != 2:
            raise ValueError("group_feature_tensor must have shape G,F")
        latent_channels = int(latent_channels)
        feature_dim = int(group_feature_tensor.shape[1])
        source = group_feature_tensor.unsqueeze(1).expand(-1, group_feature_tensor.shape[0], -1)
        target = group_feature_tensor.unsqueeze(0).expand(group_feature_tensor.shape[0], -1, -1)
        pairwise_features = torch.cat([source, target, torch.abs(source - target)], dim=-1)
        self.register_buffer("pairwise_features", pairwise_features, persistent=False)
        self.dynamic_gating_enabled = bool(dynamic_gating_enabled)
        self.norm = nn.GroupNorm(1, latent_channels)
        self.value_proj = nn.Conv1d(latent_channels, latent_channels, kernel_size=1)
        self.relation_encoder = nn.Sequential(
            nn.Linear(feature_dim * 3, int(relation_hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(relation_hidden_dim), latent_channels),
        )
        self.dynamic_relation_encoder = None
        if self.dynamic_gating_enabled:
            self.dynamic_relation_encoder = nn.Sequential(
                nn.Linear(latent_channels * 3, int(dynamic_hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(dynamic_hidden_dim), latent_channels),
            )
            nn.init.zeros_(self.dynamic_relation_encoder[-1].weight)
            nn.init.zeros_(self.dynamic_relation_encoder[-1].bias)
        self.output_proj = nn.Conv1d(latent_channels, latent_channels, kernel_size=1)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def _dynamic_relation_logits(self, dynamic_summary: Tensor, reference: Tensor) -> Tensor:
        if self.dynamic_relation_encoder is None:
            raise ValueError("dynamic relation encoder is not initialized")
        source = dynamic_summary.permute(0, 2, 1).unsqueeze(2).expand(-1, -1, dynamic_summary.shape[2], -1)
        target = dynamic_summary.permute(0, 2, 1).unsqueeze(1).expand(-1, dynamic_summary.shape[2], -1, -1)
        pairwise_features = torch.cat([source, target, torch.abs(source - target)], dim=-1)
        return self.dynamic_relation_encoder(pairwise_features.to(device=reference.device, dtype=reference.dtype))

    def forward(
        self,
        x: Tensor,
        *,
        batch_size: int | None = None,
        spatial_size: int | None = None,
        dynamic_summary: Tensor | None = None,
    ) -> Tensor:
        residual = x
        values = self.value_proj(self.norm(x))
        relation_logits = self.relation_encoder(self.pairwise_features.to(device=x.device, dtype=x.dtype)).permute(2, 0, 1)
        if self.dynamic_relation_encoder is not None:
            if dynamic_summary is None or batch_size is None or spatial_size is None:
                raise ValueError("dynamic_summary, batch_size, and spatial_size are required")
            dynamic_logits = self._dynamic_relation_logits(dynamic_summary, x).permute(0, 3, 1, 2)
            relation_logits = relation_logits.unsqueeze(0) + dynamic_logits
            relation_weights = torch.softmax(relation_logits, dim=-1)
            values = values.reshape(batch_size, spatial_size, values.shape[1], values.shape[2])
            mixed = torch.einsum("bcij,bhcj->bhci", relation_weights, values)
            mixed = mixed.reshape(batch_size * spatial_size, values.shape[2], values.shape[3])
        else:
            relation_weights = torch.softmax(relation_logits, dim=-1)
            mixed = torch.einsum("cij,ncj->nci", relation_weights, values)
        return residual + self.output_proj(mixed)


class SpectralGroupFusion(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        metadata: GroupLevelMetadata,
        mixer_type: str = "relation_gated",
        kernel_size: int = 3,
        num_blocks: int = 1,
        relation_hidden_dim: int = 32,
        dynamic_gating_enabled: bool = False,
        dynamic_hidden_dim: int = 32,
    ):
        super().__init__()
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        if mixer_type not in {"conv1d", "relation_gated"}:
            raise ValueError(f"Unsupported mixer_type: {mixer_type}")
        self.mixer_type = str(mixer_type)
        self.dynamic_gating_enabled = bool(dynamic_gating_enabled)
        group_features = build_group_feature_tensor(metadata)
        self.register_buffer("group_feature_tensor", group_features, persistent=False)
        if self.mixer_type == "conv1d":
            self.blocks = nn.ModuleList(
                ResidualGroupFusionBlock(latent_channels=latent_channels, kernel_size=kernel_size)
                for _ in range(int(num_blocks))
            )
        else:
            self.blocks = nn.ModuleList(
                RelationGatedGroupFusionBlock(
                    latent_channels=latent_channels,
                    group_feature_tensor=group_features,
                    relation_hidden_dim=relation_hidden_dim,
                    dynamic_gating_enabled=self.dynamic_gating_enabled,
                    dynamic_hidden_dim=dynamic_hidden_dim,
                )
                for _ in range(int(num_blocks))
            )

    def forward(self, x: Tensor) -> Tensor:
        batch_size, num_groups, latent_channels, height, width = x.shape
        spatial_size = height * width
        dynamic_summary = x.mean(dim=(3, 4)).permute(0, 2, 1) if self.dynamic_gating_enabled else None
        fused = x.permute(0, 3, 4, 2, 1).reshape(batch_size * spatial_size, latent_channels, num_groups)
        for block in self.blocks:
            fused = block(fused, batch_size=batch_size, spatial_size=spatial_size, dynamic_summary=dynamic_summary)
        return fused.reshape(batch_size, height, width, latent_channels, num_groups).permute(0, 4, 3, 1, 2)
