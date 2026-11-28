import torch

from src.diffusion.base_sampler import DiffusionSampler
from src.diffusion.ddim import DDIMSampler
from src.diffusion.ddpm import DDPMSampler
from src.diffusion.model_wrapper import IdentityDenoiser
from src.diffusion.schedules import CosineBetaSchedule, LinearBetaSchedule, build_schedule


def test_linear_schedule_alphas_cumprod_monotonically_decreasing():
    schedule = LinearBetaSchedule(num_timesteps=100)
    a_bar = schedule.alphas_cumprod()
    assert a_bar.shape == (100,)
    assert torch.all(a_bar[1:] <= a_bar[:-1])
    assert torch.all((a_bar >= 0) & (a_bar <= 1))


def test_cosine_schedule_alphas_cumprod_monotonically_decreasing():
    schedule = CosineBetaSchedule(num_timesteps=100)
    a_bar = schedule.alphas_cumprod()
    assert torch.all(a_bar[1:] <= a_bar[:-1] + 1e-6)


def test_build_schedule_registry():
    schedule = build_schedule("linear", num_timesteps=50)
    assert isinstance(schedule, LinearBetaSchedule)
    assert schedule.num_timesteps == 50


def test_corruption_level_endpoints():
    schedule = LinearBetaSchedule(num_timesteps=100)
    t = torch.tensor([0, 99])
    levels = schedule.corruption_level(t)
    assert levels[0].item() == 0.0
    assert levels[1].item() == 1.0


def test_forward_is_reproducible_given_same_seed():
    schedule = LinearBetaSchedule(num_timesteps=50)
    denoiser = IdentityDenoiser()
    sampler = DDPMSampler(schedule=schedule, denoiser=denoiser)
    x0 = torch.zeros(2, 3, 8, 8)

    result_a = sampler.forward(x0, t=10, seed=7)
    result_b = sampler.forward(x0, t=10, seed=7)
    assert torch.equal(result_a.x_t, result_b.x_t)


def test_forward_differs_with_different_seed():
    schedule = LinearBetaSchedule(num_timesteps=50)
    sampler = DDPMSampler(schedule=schedule, denoiser=IdentityDenoiser())
    x0 = torch.zeros(2, 3, 8, 8)

    result_a = sampler.forward(x0, t=10, seed=7)
    result_b = sampler.forward(x0, t=10, seed=8)
    assert not torch.equal(result_a.x_t, result_b.x_t)


def test_ddpm_reverse_runs_and_is_finite():
    schedule = LinearBetaSchedule(num_timesteps=20)
    sampler = DDPMSampler(schedule=schedule, denoiser=IdentityDenoiser())
    x0 = torch.zeros(1, 3, 8, 8)
    x_t = sampler.forward(x0, t=10, seed=1).x_t

    result = sampler.reverse(x_t, t_start=10, seed=42)
    assert torch.isfinite(result.x_0_hat).all()
    assert result.reverse_sampling_seed == 42


def test_ddim_reverse_deterministic_when_eta_zero():
    schedule = LinearBetaSchedule(num_timesteps=20)
    sampler = DDIMSampler(schedule=schedule, denoiser=IdentityDenoiser(), eta=0.0)
    x0 = torch.zeros(1, 3, 8, 8)
    x_t = sampler.forward(x0, t=10, seed=1).x_t

    result_a = sampler.reverse(x_t, t_start=10, seed=1, num_steps=5)
    result_b = sampler.reverse(x_t, t_start=10, seed=2, num_steps=5)
    assert torch.allclose(result_a.x_0_hat, result_b.x_0_hat)


def test_samplers_share_base_interface():
    schedule = LinearBetaSchedule(num_timesteps=20)
    denoiser = IdentityDenoiser()
    assert isinstance(DDPMSampler(schedule=schedule, denoiser=denoiser), DiffusionSampler)
    assert isinstance(DDIMSampler(schedule=schedule, denoiser=denoiser), DiffusionSampler)
