from __future__ import annotations

import torch
import torch.nn.functional as F

from src.codec.models import build_codec_model
from src.diffusion import StructuredResidualNormalizer, build_diffusion_model, linear_beta_schedule
from src.diffusion.process.targets import StructuredLatentState, structured_condition_from_codec_state, structured_residual_from_codec_states
from src.diffusion.process.training import StructuredDiffusionProcess


def _tiny_codec():
    return build_codec_model(
        {
            "name": "relational_grouped_latent_codec",
            "dataset_name": "Houston2018",
            "bands": 50,
            "grouping": {"fine": {"width": 10, "overlap": 2}},
            "latent": {"z_channels": 8, "boundary_channels": 6, "memory_tokens": 3, "memory_channels": 8},
            "encoder": {"hidden_channels": 32, "num_res_blocks": 2, "downsample_factor": 2},
            "fusion": {"mixer_type": "relation_gated", "num_blocks": 1, "relation_hidden_dim": 16},
            "relation": {"num_blocks": 2, "memory_heads": 2},
            "decoder": {"hidden_channels": 32, "num_res_blocks": 2, "upsample_factor": 2},
        }
    )


def _diffusion_config():
    return {
        "name": "structured_residual_diffusion",
        "latent": {"z_channels": 8, "boundary_channels": 6, "memory_channels": 8},
        "timestep_embedding": {"dim": 64, "hidden_dim": 128},
        "denoiser": {
            "architecture": "sr3_structured_z_b_unet",
            "inner_channel": 32,
            "channel_mults": [1, 2],
            "res_blocks": 1,
            "norm_groups": 8,
            "dropout": 0.0,
            "attention_heads": 1,
        },
        "parameterization": "v_prediction",
    }


def test_phase2_structured_denoiser_forward_shapes() -> None:
    codec = _tiny_codec()
    hr = torch.rand(2, 50, 16, 16)
    lr = F.interpolate(hr, scale_factor=0.25, mode="bilinear", align_corners=False)
    hr_state = codec.encode(hr)
    lr_state = codec.encode(F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False))
    target = structured_residual_from_codec_states(hr_state, lr_state)
    condition = structured_condition_from_codec_state(lr_state, scale=4)
    normalizer = StructuredResidualNormalizer.from_config({"enabled": True, "granularity": {"z": "per_group", "b": "per_boundary"}})
    normalizer.update(target)
    normalizer.finalize()
    target_norm = normalizer.normalize(target)
    cond_norm = normalizer.clone_for_condition_scale().normalize(StructuredLatentState(condition.z, condition.b))
    condition.z = cond_norm.z
    condition.b = cond_norm.b
    process = StructuredDiffusionProcess(linear_beta_schedule(10))
    timesteps = torch.tensor([1, 5])
    noise = StructuredLatentState(z=torch.randn_like(target_norm.z), b=torch.randn_like(target_norm.b))
    noisy = process.q_sample(target_norm, timesteps, noise)
    model = build_diffusion_model(_diffusion_config(), codec.metadata)
    pred = model(noisy, condition, timesteps)
    assert pred.z.shape == target_norm.z.shape
    assert pred.b.shape == target_norm.b.shape
