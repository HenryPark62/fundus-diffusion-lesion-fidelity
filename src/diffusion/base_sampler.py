"""Shared forward/reverse interface for DDPM and DDIM.

This is the seam referenced by requirement 12 ("Design modules so DDPM and
DDIM can later share the same evaluation interface"): evaluation code
(``src/metrics``, ``scripts/evaluate.py``) should depend only on
:class:`DiffusionSampler`, never on ``DDPMSampler``/``DDIMSampler``
directly, so swapping the sampler changes nothing else.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from src.diffusion.model_wrapper import Denoiser
from src.diffusion.schedules import NoiseSchedule
from src.utils.checks import check_finite
from src.utils.seed import seeded_generator


@dataclass
class ForwardResult:
    x_t: torch.Tensor
    noise: torch.Tensor
    t: torch.Tensor
    log_snr: torch.Tensor
    corruption_level: torch.Tensor
    seed: int | None = None
    """The forward_noise_seed used to draw `noise`, or None if `noise` was
    supplied explicitly by the caller instead of being drawn here."""


@dataclass
class ReverseResult:
    """One stochastic reverse-sampling draw, x_t -> x_0_hat. Evaluating
    ``num_reverse_draws > 1`` draws with different ``reverse_sampling_seed``
    values (same ``x_t``) is how U_F(t) reverse-sampling uncertainty is
    estimated downstream."""

    x_0_hat: torch.Tensor
    reverse_sampling_seed: int
    num_steps: int


def corrupt(
    x0: torch.Tensor,
    t: int,
    schedule: NoiseSchedule,
    noise: torch.Tensor | None = None,
    seed: int | None = None,
) -> ForwardResult:
    """Direct forward-corruption API: x_t = sqrt(alpha_bar_t) x0 +
    sqrt(1 - alpha_bar_t) * epsilon.

    Exactly one of `noise` / `seed` must be given. Passing `noise` directly
    (rather than only ever drawing it from a seed) is required so later
    experiments can hold x0 and epsilon fixed while varying other controlled
    conditions — the forward noise realization must never be hidden inside
    an irreproducible random call.

    Sampler-agnostic: DDPM and DDIM share the same forward process, so this
    lives outside :class:`DiffusionSampler` and both
    :meth:`DiffusionSampler.forward` implementations call it.
    """
    if (noise is None) == (seed is None):
        raise ValueError("corrupt() requires exactly one of `noise` or `seed`, not both/neither")

    check_finite(x0, name="x0")
    device = x0.device

    if noise is None:
        # Always draw on CPU (then move to `device`) so forward noise is
        # reproducible independent of GPU nondeterminism.
        generator = seeded_generator(seed, device="cpu")
        noise = torch.randn(x0.shape, generator=generator).to(device)
    else:
        if noise.shape != x0.shape:
            raise ValueError(f"noise.shape {tuple(noise.shape)} must match x0.shape {tuple(x0.shape)}")
        check_finite(noise, name="noise")
        noise = noise.to(device)

    t_tensor = torch.full((x0.shape[0],), t, dtype=torch.long, device=device)
    alphas_cumprod = schedule.alphas_cumprod().to(device)
    a_bar = alphas_cumprod[t_tensor].view(-1, *([1] * (x0.dim() - 1)))

    x_t = a_bar.sqrt() * x0 + (1 - a_bar).sqrt() * noise
    check_finite(x_t, name="x_t")

    return ForwardResult(
        x_t=x_t,
        noise=noise,
        t=t_tensor,
        log_snr=schedule.log_snr(t_tensor),
        corruption_level=schedule.corruption_level(t_tensor),
        seed=seed,
    )


class DiffusionSampler(ABC):
    """Common interface implemented by :class:`~src.diffusion.ddpm.DDPMSampler`
    and :class:`~src.diffusion.ddim.DDIMSampler`."""

    name: str

    def __init__(self, schedule: NoiseSchedule, denoiser: Denoiser):
        self.schedule = schedule
        self.denoiser = denoiser

    def forward(
        self,
        x_0: torch.Tensor,
        t: int,
        seed: int | None = None,
        noise: torch.Tensor | None = None,
    ) -> ForwardResult:
        """Apply the forward corruption process q(x_t | x_0) at timestep
        ``t``. Thin wrapper around the sampler-agnostic :func:`corrupt`,
        using this sampler's schedule. See :func:`corrupt` for the
        noise/seed contract."""
        return corrupt(x_0, t, self.schedule, noise=noise, seed=seed)

    @abstractmethod
    def reverse(self, x_t: torch.Tensor, t_start: int, seed: int, num_steps: int | None = None) -> ReverseResult:
        """Run the reverse (denoising) process from ``x_t`` at ``t_start``
        back to an estimate of x_0, using a generator scoped to ``seed``
        (the run's ``reverse_sampling_seed``). Must support starting from
        any intermediate ``t_start`` (partial reconstruction), not only
        ``t_start = T-1`` (full unconditional generation)."""
