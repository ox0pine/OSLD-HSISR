from __future__ import annotations

from torch import Tensor, nn

from src.codec.grouping.metadata.relation import RelationalGroupMetadata
from src.codec.grouping.overlap.extract import extract_grouped_spectral_patches
from src.codec.group_local import SpectralGroupEncoder, SpectralGroupFusion


class GroupedLatentEncoder(nn.Module):
    def __init__(self, metadata: RelationalGroupMetadata, config: dict):
        super().__init__()
        latent_cfg = config.get("latent", {})
        encoder_cfg = config.get("encoder", {})
        fusion_cfg = config.get("fusion", config.get("spectral_group", {}).get("fusion", {}))
        self.z_channels = int(latent_cfg.get("z_channels", latent_cfg.get("channels", 8)))
        hidden_channels = int(encoder_cfg.get("hidden_channels", config.get("spectral_group", {}).get("hidden_channels", 128)))
        num_res_blocks = int(encoder_cfg.get("num_res_blocks", config.get("spectral_group", {}).get("num_res_blocks", 4)))
        downsample_factor = int(encoder_cfg.get("downsample_factor", config.get("spectral_group", {}).get("downsample_factor", 2)))
        self.encoder = SpectralGroupEncoder(metadata.groups.max_width, hidden_channels, self.z_channels, num_res_blocks, downsample_factor)
        self.fusion = SpectralGroupFusion(
            latent_channels=self.z_channels,
            metadata=metadata.groups,
            mixer_type=str(fusion_cfg.get("mixer_type", "relation_gated")),
            kernel_size=int(fusion_cfg.get("kernel_size", 3)),
            num_blocks=int(fusion_cfg.get("num_blocks", 1)),
            relation_hidden_dim=int(fusion_cfg.get("relation_hidden_dim", 32)),
            dynamic_gating_enabled=bool(fusion_cfg.get("dynamic_gating_enabled", False)),
            dynamic_hidden_dim=int(fusion_cfg.get("dynamic_hidden_dim", fusion_cfg.get("relation_hidden_dim", 32))),
        )

    def forward(self, x: Tensor, metadata: RelationalGroupMetadata) -> tuple[Tensor, dict]:
        grouped, fine_mask = extract_grouped_spectral_patches(x, metadata.groups)
        encoded = self.encoder(grouped)
        fused = self.fusion(encoded)
        return fused, {"grouped_input": grouped, "fine_mask": fine_mask}
