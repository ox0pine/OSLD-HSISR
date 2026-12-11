from __future__ import annotations

import pytest
import torch

from src.diffusion.process.targets import StructuredCondition, StructuredLatentState, randn_like_structured_state
from src.diffusion.process.training import StructuredDiffusionProcess
from src.diffusion.samplers.ddim.sampler import StructuredDDIMSampler
from src.diffusion.schedulers.beta import linear_beta_schedule


class _RecordingDenoiser:
    def __init__(self) -> None:
        self.source_timesteps: list[int] = []

    def __call__(self, sample: StructuredLatentState, condition: StructuredCondition, timesteps: torch.Tensor) -> StructuredLatentState:
        self.source_timesteps.extend(int(value) for value in timesteps.detach().cpu().tolist())
        return StructuredLatentState(z=torch.zeros_like(sample.z), b=torch.zeros_like(sample.b))


def _sampling_inputs() -> tuple[StructuredLatentState, StructuredCondition]:
    state = StructuredLatentState(
        z=torch.randn(1, 1, 2, 2, 2),
        b=torch.randn(1, 1, 2, 2, 2),
    )
    condition = StructuredCondition(
        z=torch.zeros_like(state.z),
        b=torch.zeros_like(state.b),
        m=torch.zeros(1, 1, 2),
    )
    return state, condition


def test_structured_v_prediction_round_trip() -> None:
    process = StructuredDiffusionProcess(linear_beta_schedule(10))
    x0 = StructuredLatentState(
        z=torch.randn(2, 3, 4, 8, 8),
        b=torch.randn(2, 2, 5, 8, 8),
    )
    noise = randn_like_structured_state(x0)
    timesteps = torch.tensor([1, 8])
    x_t = process.q_sample(x0, timesteps, noise)
    v = process.compute_training_target(x0, noise, timesteps, parameterization="v_prediction")
    x0_hat = process.predict_x0_from_v(x_t, v, timesteps)
    eps_hat = process.predict_eps_from_v(x_t, v, timesteps)
    assert torch.allclose(x0_hat.z, x0.z, atol=1e-5)
    assert torch.allclose(x0_hat.b, x0.b, atol=1e-5)
    assert torch.allclose(eps_hat.z, noise.z, atol=1e-5)
    assert torch.allclose(eps_hat.b, noise.b, atol=1e-5)


@pytest.mark.parametrize("num_steps", [1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20])
def test_fixed_ddim_k_steps_use_k_positive_sources_and_one_terminal_transition(num_steps: int) -> None:
    process = StructuredDiffusionProcess(linear_beta_schedule(32))
    sampler = StructuredDDIMSampler(process.scheduler)
    state, condition = _sampling_inputs()
    model = _RecordingDenoiser()

    output = sampler.sample(
        model,
        condition,
        state,
        num_steps=num_steps,
        eta=0.0,
        init_mode="zero_normalized",
    )

    sources = output.timesteps or []
    nodes = [*sources, 0]
    assert model.source_timesteps == sources
    assert len(sources) == num_steps
    assert output.denoiser_calls == num_steps
    assert output.step_count == num_steps
    assert len(nodes) == num_steps + 1
    assert all(0 < timestep < process.scheduler.num_train_timesteps for timestep in sources)
    assert all(source > target for source, target in zip(nodes, nodes[1:]))
    assert nodes.count(0) == 1


def test_fixed_ddim_schedule_uses_nonterminal_sources_at_expected_nodes() -> None:
    process = StructuredDiffusionProcess(linear_beta_schedule(1000))
    scheduler = process.scheduler
    assert scheduler.build_inference_timesteps(1, device="cpu").tolist() == [999]
    assert scheduler.build_inference_timesteps(2, device="cpu").tolist() == [999, 500]
    assert scheduler.build_inference_timesteps(3, device="cpu").tolist() == [999, 666, 333]



def test_fixed_ddim_rejects_more_transitions_than_nonterminal_sources() -> None:
    process = StructuredDiffusionProcess(linear_beta_schedule(10))
    assert process.scheduler.build_inference_timesteps(9, device="cpu").tolist() == list(range(9, 0, -1))
    with pytest.raises(ValueError, match="nonterminal DDIM source timesteps"):
        process.scheduler.build_inference_timesteps(10, device="cpu")
