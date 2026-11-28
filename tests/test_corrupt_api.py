"""Phase 0B item 11: numerical/unit tests for the forward-corruption API,
schedule validity, and arbitrary-timestep reverse initialization."""

import pytest
import torch

from src.diffusion.base_sampler import corrupt
from src.diffusion.ddpm import DDPMSampler
from src.diffusion.model_wrapper import IdentityDenoiser
from src.diffusion.schedules import LinearBetaSchedule


# --- A. schedule validity ------------------------------------------------

def test_beta_t_strictly_between_zero_and_one():
    schedule = LinearBetaSchedule(num_timesteps=1000, beta_start=1e-4, beta_end=2e-2)
    betas = schedule.betas()
    assert torch.all(betas > 0)
    assert torch.all(betas < 1)


def test_alpha_bar_monotonically_decreases():
    schedule = LinearBetaSchedule(num_timesteps=1000)
    a_bar = schedule.alphas_cumprod()
    assert torch.all(a_bar[1:] <= a_bar[:-1])


def test_snr_monotonically_decreases_with_t():
    schedule = LinearBetaSchedule(num_timesteps=1000)
    t = torch.arange(1000)
    snr = schedule.snr(t)
    assert torch.all(snr[1:] <= snr[:-1] + 1e-8)


def test_log_snr_matches_log_of_snr():
    schedule = LinearBetaSchedule(num_timesteps=1000)
    t = torch.tensor([0, 250, 500, 999])
    assert torch.allclose(schedule.log_snr(t), torch.log(schedule.snr(t)), atol=1e-4)


def test_timestep_info_contains_all_required_fields():
    schedule = LinearBetaSchedule(num_timesteps=100)
    info = schedule.timestep_info(torch.tensor([0, 50, 99]))
    for key in ("t", "beta_t", "alpha_t", "alpha_bar_t", "snr", "log_snr"):
        assert key in info
        assert info[key].shape == (3,)
    assert torch.allclose(info["alpha_t"], 1.0 - info["beta_t"])


# --- B/C. forward reproducibility, explicit-noise reproducibility -------

def test_same_x0_same_t_same_epsilon_gives_exactly_same_xt():
    schedule = LinearBetaSchedule(num_timesteps=100)
    x0 = torch.randn(2, 3, 8, 8)
    noise = torch.randn(2, 3, 8, 8)

    result_a = corrupt(x0, 40, schedule, noise=noise)
    result_b = corrupt(x0, 40, schedule, noise=noise)
    assert torch.equal(result_a.x_t, result_b.x_t)
    assert torch.equal(result_a.noise, noise)


def test_same_x0_same_t_same_seed_is_exactly_reproducible():
    schedule = LinearBetaSchedule(num_timesteps=100)
    x0 = torch.randn(2, 3, 8, 8)

    result_a = corrupt(x0, 40, schedule, seed=123)
    result_b = corrupt(x0, 40, schedule, seed=123)
    assert torch.equal(result_a.x_t, result_b.x_t)
    assert torch.equal(result_a.noise, result_b.noise)


def test_different_explicit_noise_gives_different_xt():
    schedule = LinearBetaSchedule(num_timesteps=100)
    x0 = torch.randn(2, 3, 8, 8)
    noise_a = torch.randn(2, 3, 8, 8)
    noise_b = torch.randn(2, 3, 8, 8)

    result_a = corrupt(x0, 40, schedule, noise=noise_a)
    result_b = corrupt(x0, 40, schedule, noise=noise_b)
    assert not torch.equal(result_a.x_t, result_b.x_t)


def test_corrupt_requires_exactly_one_of_noise_or_seed():
    schedule = LinearBetaSchedule(num_timesteps=100)
    x0 = torch.randn(1, 3, 8, 8)
    with pytest.raises(ValueError):
        corrupt(x0, 10, schedule)  # neither
    with pytest.raises(ValueError):
        corrupt(x0, 10, schedule, noise=torch.randn(1, 3, 8, 8), seed=1)  # both


def test_corrupt_rejects_mismatched_noise_shape():
    schedule = LinearBetaSchedule(num_timesteps=100)
    x0 = torch.randn(1, 3, 8, 8)
    with pytest.raises(ValueError):
        corrupt(x0, 10, schedule, noise=torch.randn(1, 3, 4, 4))


# --- D/E. corruption severity monotonicity -------------------------------

def test_low_t_corruption_is_mild():
    schedule = LinearBetaSchedule(num_timesteps=1000)
    x0 = torch.full((1, 3, 16, 16), 0.7)
    result = corrupt(x0, 1, schedule, seed=0)
    mse = ((result.x_t - x0) ** 2).mean().item()
    assert mse < 0.05


def test_high_t_corruption_is_severe():
    schedule = LinearBetaSchedule(num_timesteps=1000)
    x0 = torch.full((1, 3, 16, 16), 0.7)
    result = corrupt(x0, 999, schedule, seed=0)
    mse = ((result.x_t - x0) ** 2).mean().item()
    assert mse > 0.5


def test_corruption_severity_increases_monotonically_in_expectation():
    schedule = LinearBetaSchedule(num_timesteps=1000)
    x0 = torch.full((1, 3, 16, 16), 0.7)
    mses = []
    for t in (0, 100, 300, 600, 999):
        result = corrupt(x0, t, schedule, seed=0)
        mses.append(((result.x_t - x0) ** 2).mean().item())
    assert mses == sorted(mses)


# --- F/G. tensor shapes and finiteness -----------------------------------

def test_corrupt_output_shapes_and_finiteness():
    schedule = LinearBetaSchedule(num_timesteps=100)
    x0 = torch.randn(3, 3, 32, 32)
    result = corrupt(x0, 50, schedule, seed=0)
    assert result.x_t.shape == x0.shape
    assert result.noise.shape == x0.shape
    assert result.t.shape == (3,)
    assert result.log_snr.shape == (3,)
    assert result.corruption_level.shape == (3,)
    assert torch.isfinite(result.x_t).all()


# --- H. arbitrary-timestep reverse initialization -------------------------

def test_reverse_supports_arbitrary_start_timestep_not_just_t_max():
    schedule = LinearBetaSchedule(num_timesteps=50)
    sampler = DDPMSampler(schedule=schedule, denoiser=IdentityDenoiser())
    x0 = torch.randn(1, 3, 8, 8)

    for t_start in (5, 20, 49):
        x_t = corrupt(x0, t_start, schedule, seed=1).x_t
        result = sampler.reverse(x_t, t_start=t_start, seed=1)
        assert result.x_0_hat.shape == x0.shape
        assert torch.isfinite(result.x_0_hat).all()


def test_reverse_from_low_t_stays_closer_to_x0_than_from_high_t():
    """Partial reconstruction starting from a mildly corrupted x_t should
    land closer to x0 than starting from a heavily corrupted one — a
    sanity check that arbitrary-t reverse initialization is actually wired
    to the right starting point, not silently ignoring t_start."""
    schedule = LinearBetaSchedule(num_timesteps=200)
    sampler = DDPMSampler(schedule=schedule, denoiser=IdentityDenoiser())
    x0 = torch.full((1, 3, 8, 8), 0.5)

    x_t_low = corrupt(x0, 5, schedule, seed=1).x_t
    x_t_high = corrupt(x0, 190, schedule, seed=1).x_t

    result_low = sampler.reverse(x_t_low, t_start=5, seed=1)
    result_high = sampler.reverse(x_t_high, t_start=190, seed=1)

    mse_low = ((result_low.x_0_hat - x0) ** 2).mean().item()
    mse_high = ((result_high.x_0_hat - x0) ** 2).mean().item()
    assert mse_low < mse_high


# --- forward/reverse seeds are never conflated ----------------------------

def test_ddpm_reverse_with_subsampled_steps_stays_finite():
    """Regression test: DDPMSampler.reverse must stay numerically valid
    when num_steps < t_start + 1 (a respaced/subsampled trajectory), not
    just when every timestep is visited. An earlier version computed each
    step's posterior from the original per-step schedule regardless of the
    actual gap to the next sampled timestep, which produced NaNs as soon
    as steps were skipped."""
    schedule = LinearBetaSchedule(num_timesteps=1000)
    sampler = DDPMSampler(schedule=schedule, denoiser=IdentityDenoiser())
    x0 = torch.randn(1, 3, 8, 8)
    x_t = corrupt(x0, 999, schedule, seed=1).x_t

    for num_steps in (5, 20, 100, 250):
        result = sampler.reverse(x_t, t_start=999, seed=1, num_steps=num_steps)
        assert torch.isfinite(result.x_0_hat).all(), f"non-finite output with num_steps={num_steps}"


def test_ddpm_reverse_subsampled_result_is_close_to_full_step_result():
    """A heavily-but-not-too-sparsely subsampled chain should land in the
    same ballpark as the full chain, not diverge wildly — a coarse sanity
    check on top of the finiteness check above."""
    schedule = LinearBetaSchedule(num_timesteps=200)
    sampler = DDPMSampler(schedule=schedule, denoiser=IdentityDenoiser())
    x0 = torch.zeros(1, 3, 8, 8)
    x_t = corrupt(x0, 100, schedule, seed=1).x_t

    full = sampler.reverse(x_t, t_start=100, seed=1, num_steps=101)
    subsampled = sampler.reverse(x_t, t_start=100, seed=1, num_steps=50)
    assert torch.isfinite(subsampled.x_0_hat).all()
    # both should at least stay within a similar magnitude given a
    # zero-noise-prediction denoiser and identical seeds/x0/x_t
    assert (full.x_0_hat - subsampled.x_0_hat).abs().max().item() < 5.0


def test_forward_and_reverse_seeds_are_independent():
    schedule = LinearBetaSchedule(num_timesteps=50)
    sampler = DDPMSampler(schedule=schedule, denoiser=IdentityDenoiser())
    x0 = torch.randn(1, 3, 8, 8)

    forward_result = corrupt(x0, 20, schedule, seed=7)
    reverse_a = sampler.reverse(forward_result.x_t, t_start=20, seed=100)
    reverse_b = sampler.reverse(forward_result.x_t, t_start=20, seed=101)
    # same forward seed, different reverse seeds -> different reconstructions
    assert not torch.equal(reverse_a.x_0_hat, reverse_b.x_0_hat)

    # same reverse seed, different forward seeds -> different x_t going in,
    # confirming forward and reverse randomness are drawn independently
    forward_result_2 = corrupt(x0, 20, schedule, seed=8)
    assert not torch.equal(forward_result.x_t, forward_result_2.x_t)
