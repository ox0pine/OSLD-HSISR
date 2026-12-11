from __future__ import annotations

from torch import Tensor, nn

from src.codec.decoder.grouped_reconstruction import BoundaryConsistentGroupedDecoder
from src.codec.encoder.boundary_latent import BoundaryLatentEncoder
from src.codec.encoder.grouped_latent import GroupedLatentEncoder
from src.codec.grouping.metadata.relation import RelationalGroupMetadata, build_relational_group_config
from src.codec.interaction.boundary_exchange import BoundaryExchangeBlock
from src.codec.interaction.relation_graph import GroupRelationBlock
from src.codec.memory.global_tokens import GlobalMemoryInitializer
from src.codec.models.types import CodecOutput, GroupedLatentState


class RelationalGroupedLatentCodec(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = dict(config)
        dataset_name = str(config.get("dataset_name", config.get("dataset", "Houston2018")))
        bands = int(config.get("bands", config.get("expected_bands", 50)))
        grouping_cfg = config.get("grouping", {})
        self.metadata: RelationalGroupMetadata = build_relational_group_config(dataset_name, bands, grouping_cfg)

        latent_cfg = config.get("latent", {})
        relation_cfg = config.get("relation", {})
        boundary_cfg = config.get("boundary", {})
        memory_cfg = config.get("memory", {})
        self.z_channels = int(latent_cfg.get("z_channels", latent_cfg.get("channels", 8)))
        self.boundary_channels = int(latent_cfg.get("boundary_channels", 8))
        self.memory_tokens = int(latent_cfg.get("memory_tokens", 4))
        self.memory_channels = int(latent_cfg.get("memory_channels", self.z_channels))
        self.relation_blocks = int(relation_cfg.get("num_blocks", 3))
        self.boundary_enabled = bool(boundary_cfg.get("enabled", True))
        self.boundary_exchange_enabled = self.boundary_enabled and bool(boundary_cfg.get("exchange_enabled", True))
        self.memory_enabled = bool(memory_cfg.get("enabled", True))
        self.memory_interaction_enabled = self.memory_enabled and bool(memory_cfg.get("interaction_enabled", True))

        self.encoder = GroupedLatentEncoder(self.metadata, config)
        self.boundary_encoder = BoundaryLatentEncoder(self.z_channels, self.boundary_channels) if self.boundary_enabled else None
        self.memory_initializer = (
            GlobalMemoryInitializer(
                self.z_channels,
                self.boundary_channels,
                self.memory_tokens,
                self.memory_channels,
                num_heads=int(relation_cfg.get("memory_heads", 4)),
                use_boundary_context=self.boundary_enabled,
            )
            if self.memory_enabled
            else None
        )
        self.group_blocks = nn.ModuleList(
            GroupRelationBlock(
                self.z_channels,
                self.boundary_channels,
                self.memory_channels,
                use_boundary_context=self.boundary_enabled,
                use_memory_context=self.memory_interaction_enabled,
            )
            for _ in range(self.relation_blocks)
        )
        self.boundary_blocks = nn.ModuleList(
            BoundaryExchangeBlock(self.z_channels, self.boundary_channels)
            for _ in range(self.relation_blocks if self.boundary_exchange_enabled else 0)
        )
        self.decoder = BoundaryConsistentGroupedDecoder(self.metadata, config)

    def _relations(self, reference: Tensor):
        return self.metadata.relations.to(device=reference.device)

    def _zero_boundary_like(self, z: Tensor) -> Tensor:
        batch, _, _, height, width = z.shape
        boundary_count = max(1, int(self.metadata.relations.boundary_to_groups.shape[0]))
        return z.new_zeros((batch, boundary_count, self.boundary_channels, height, width))

    def _zero_memory_like(self, z: Tensor) -> Tensor:
        batch = z.shape[0]
        token_count = max(1, self.memory_tokens)
        return z.new_zeros((batch, token_count, self.memory_channels))

    def _encode_state(self, x: Tensor) -> tuple[GroupedLatentState, dict]:
        z, encoder_aux = self.encoder(x, self.metadata)
        b = self.boundary_encoder(z, self.metadata) if self.boundary_encoder is not None else self._zero_boundary_like(z)
        m = self.memory_initializer(z, b) if self.memory_initializer is not None else self._zero_memory_like(z)
        relations = self._relations(z)
        for index, group_block in enumerate(self.group_blocks):
            z, b, m = group_block(z, b, m, relations)
            if self.boundary_exchange_enabled:
                z, b = self.boundary_blocks[index](z, b, relations)
        state = GroupedLatentState(z=z, b=b, m=m, output_size=tuple(x.shape[-2:]))
        state.encoder_aux = encoder_aux  # type: ignore[attr-defined]
        return state, encoder_aux

    def encode(self, x: Tensor) -> GroupedLatentState:
        state, _ = self._encode_state(x)
        return state

    def decode(self, latents: GroupedLatentState) -> Tensor:
        reconstruction, _ = self.decoder(latents.z, latents.b, self.metadata, latents.output_size or tuple(latents.z.shape[-2:]))
        return reconstruction

    def forward(self, x: Tensor) -> CodecOutput:
        state, encoder_aux = self._encode_state(x)
        reconstruction, decoder_aux = self.decoder(state.z, state.b, self.metadata, state.output_size or tuple(x.shape[-2:]))
        return CodecOutput(
            reconstruction=reconstruction,
            latents=state,
            aux={**encoder_aux, **decoder_aux, "metadata": self.metadata, "memory_tokens": state.m},
        )
