from __future__ import annotations

import torch

from src.codec.models import build_codec_model


def _tiny_codec():
    return build_codec_model({
        "name": "relational_grouped_latent_codec",
        "dataset_name": "Houston2018",
        "bands": 50,
        "grouping": {"fine": {"width": 10, "overlap": 2}},
        "latent": {"z_channels": 8, "boundary_channels": 6, "memory_tokens": 3, "memory_channels": 8},
        "encoder": {"hidden_channels": 32, "num_res_blocks": 2, "downsample_factor": 2},
        "relation": {"num_blocks": 2, "memory_heads": 2},
        "decoder": {"hidden_channels": 32, "num_res_blocks": 2, "upsample_factor": 2},
    })


def test_codec_forward_shapes_and_structured_state_affect_decode():
    model = _tiny_codec()
    x = torch.rand(2, 50, 16, 16)
    output = model(x)
    assert output.reconstruction.shape == x.shape
    assert output.latents.z.ndim == 5
    assert output.latents.b.ndim == 5
    assert output.latents.m.ndim == 3
    assert output.latents.z.shape[-2:] == (8, 8)
    assert output.latents.b.shape[-2:] == (8, 8)
    assert output.latents.m.shape[1] == 3

    base = model.decode(output.latents)
    changed_z = output.latents.clone()
    changed_z.z = changed_z.z + 0.1
    changed_b = output.latents.clone()
    changed_b.b = changed_b.b + 0.1
    changed_m = output.latents.clone()
    changed_m.m = changed_m.m + 0.1

    assert not torch.allclose(base, model.decode(changed_z))
    assert not torch.allclose(base, model.decode(changed_b))
    assert torch.allclose(base, model.decode(changed_m), atol=1e-6)
