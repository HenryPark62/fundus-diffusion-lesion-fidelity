"""Noise schedules: map a discrete timestep t to (alpha_cumprod, log-SNR).

Both DDPM and DDIM samplers consume a schedule rather than computing betas
inline, so the same schedule instance (and thus the same log-SNR axis used
for R_F(t) / U_F(t) analysis) is guaranteed to be shared between them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


class NoiseSchedule(ABC):
    num_timesteps: int

    @abstractmethod
    def alphas_cumprod(self) -> torch.Tensor:
        """Return the length-``num_timesteps`` tensor of cumulative-product
        alphas (\\bar{alpha}_t), t = 0..T-1."""

    def betas(self) -> torch.Tensor:
        """Return the length-``num_timesteps`` tensor of beta_t, derived
        generically from ``alphas_cumprod`` (beta_t = 1 - alpha_bar_t /
        alpha_bar_{t-1}, with alpha_bar_{-1} := 1) so it is correct
        regardless of how a given schedule parameterizes alpha_bar_t."""
        alphas_cumprod = self.alphas_cumprod()
        alpha_bar_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        return 1.0 - alphas_cumprod / alpha_bar_prev

    def alphas(self) -> torch.Tensor:
        """Return the length-``num_timesteps`` tensor of alpha_t = 1 - beta_t."""
        return 1.0 - self.betas()

    def snr(self, t: torch.Tensor) -> torch.Tensor:
        """SNR(t) = alpha_bar_t / (1 - alpha_bar_t), indexed by integer
        timestep tensor ``t``."""
        alphas_cumprod = self.alphas_cumprod().to(t.device)
        a_bar = alphas_cumprod[t]
        return a_bar / (1.0 - a_bar)

    def log_snr(self, t: torch.Tensor) -> torch.Tensor:
        """log SNR(t) = log(alpha_bar_t) - log1p(-alpha_bar_t), indexed by
        integer timestep tensor ``t``. Computed via log1p rather than
        log(1 - alpha_bar_t) for numerical stability as alpha_bar_t -> 1
        (t -> 0, near-clean) or alpha_bar_t -> 0 (t -> T-1, near-noise)."""
        alphas_cumprod = self.alphas_cumprod().to(t.device)
        a_bar = alphas_cumprod[t]
        return torch.log(a_bar) - torch.log1p(-a_bar)

    def timestep_info(self, t: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return {t, beta_t, alpha_t, alpha_bar_t, snr, log_snr} for the
        given integer timestep tensor — the full per-timestep record
        required for corruption provenance/logging."""
        alphas_cumprod = self.alphas_cumprod().to(t.device)
        betas = self.betas().to(t.device)
        alphas = self.alphas().to(t.device)
        return {
            "t": t,
            "beta_t": betas[t],
            "alpha_t": alphas[t],
            "alpha_bar_t": alphas_cumprod[t],
            "snr": self.snr(t),
            "log_snr": self.log_snr(t),
        }

    def corruption_level(self, t: torch.Tensor) -> torch.Tensor:
        """Normalized corruption level in [0, 1], t=0 -> 0 (clean),
        t=T-1 -> ~1 (fully corrupted). Used as the x-axis for Q_global(t),
        R_F(t), U_F(t) plots so results are comparable across schedules with
        different ``num_timesteps``."""
        return t.float() / (self.num_timesteps - 1)


@dataclass(frozen=True)
class LinearBetaSchedule(NoiseSchedule):
    num_timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 2e-2

    def alphas_cumprod(self) -> torch.Tensor:
        betas = torch.linspace(self.beta_start, self.beta_end, self.num_timesteps)
        alphas = 1.0 - betas
        return torch.cumprod(alphas, dim=0)


@dataclass(frozen=True)
class CosineBetaSchedule(NoiseSchedule):
    """Nichol & Dhariwal (2021) cosine schedule."""

    num_timesteps: int = 1000
    s: float = 0.008

    def alphas_cumprod(self) -> torch.Tensor:
        steps = self.num_timesteps + 1
        t = torch.linspace(0, self.num_timesteps, steps) / self.num_timesteps
        f_t = torch.cos((t + self.s) / (1 + self.s) * torch.pi / 2) ** 2
        alphas_cumprod = f_t / f_t[0]
        return alphas_cumprod[1:]


SCHEDULE_REGISTRY: dict[str, type[NoiseSchedule]] = {
    "linear": LinearBetaSchedule,
    "cosine": CosineBetaSchedule,
}


def build_schedule(name: str, **kwargs) -> NoiseSchedule:
    if name not in SCHEDULE_REGISTRY:
        raise ValueError(f"Unknown schedule '{name}'. Available: {list(SCHEDULE_REGISTRY)}")
    return SCHEDULE_REGISTRY[name](**kwargs)


def pick_log_snr_spaced_timesteps(schedule: NoiseSchedule, t_min: int, t_max: int, n: int) -> list[int]:
    """Choose `n` integer timesteps in [t_min, t_max] spaced as evenly as
    possible in log-SNR (not in raw t) — the schedule's log-SNR is highly
    nonlinear in t, so evenly-spaced raw timesteps would oversample the
    near-clean region and undersample the informative mid-corruption
    region. Includes t_min and t_max as the endpoints. Used to build both
    the Phase 0B forward-QC grid and the Phase 0C corruption grid, so the
    two phases pick timesteps the same principled way."""
    candidate_t = torch.arange(t_min, t_max + 1)
    log_snr = schedule.log_snr(candidate_t)
    targets = torch.linspace(log_snr[0].item(), log_snr[-1].item(), n)
    chosen = sorted({int(candidate_t[torch.argmin((log_snr - target).abs())].item()) for target in targets})
    return chosen
