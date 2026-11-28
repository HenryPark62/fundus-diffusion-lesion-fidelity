"""DDIM reverse sampling (Song et al., 2021).

``eta=0`` gives the deterministic DDIM trajectory; ``eta>0`` interpolates
towards DDPM-like stochasticity. Both DDPM and DDIM remain useful for the
study's reverse-sampling uncertainty U_F(t): DDPM's per-step noise and
DDIM's ``eta`` are the two controllable sources of stochasticity whose
effect on lesion recoverability this framework is designed to compare.
"""

from __future__ import annotations

import torch

from src.diffusion.base_sampler import DiffusionSampler, ReverseResult
from src.utils.checks import check_finite
from src.utils.seed import seeded_generator


class DDIMSampler(DiffusionSampler):
    name = "ddim"

    def __init__(self, *args, eta: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.eta = eta

    def reverse(self, x_t: torch.Tensor, t_start: int, seed: int, num_steps: int | None = None) -> ReverseResult:
        device = x_t.device
        generator = seeded_generator(seed, device="cpu")

        alphas_cumprod = self.schedule.alphas_cumprod().to(device)
        num_steps = num_steps or (t_start + 1)
        timesteps = torch.linspace(t_start, 0, num_steps, dtype=torch.long, device=device)
        next_timesteps = torch.cat([timesteps[1:], torch.tensor([-1], device=device)])

        x = x_t
        for t, t_next in zip(timesteps, next_timesteps):
            t_batch = torch.full((x.shape[0],), int(t), dtype=torch.long, device=device)
            eps_hat = self.denoiser.predict_noise(x, t_batch)
            check_finite(eps_hat, name=f"eps_hat @ t={int(t)}")

            a_bar_t = alphas_cumprod[t].view(-1, *([1] * (x.dim() - 1)))
            a_bar_next = (
                alphas_cumprod[t_next].view(-1, *([1] * (x.dim() - 1)))
                if int(t_next) >= 0
                else torch.ones_like(a_bar_t)
            )

            x0_pred = (x - (1 - a_bar_t).sqrt() * eps_hat) / a_bar_t.sqrt()

            sigma_t = self.eta * (
                ((1 - a_bar_next) / (1 - a_bar_t)).sqrt()
                * (1 - a_bar_t / a_bar_next).sqrt()
            )
            dir_coeff = (1 - a_bar_next - sigma_t**2).clamp(min=0.0).sqrt()

            x = a_bar_next.sqrt() * x0_pred + dir_coeff * eps_hat
            if self.eta > 0 and int(t_next) >= 0:
                noise = torch.randn(x.shape, generator=generator).to(device)
                x = x + sigma_t * noise

            check_finite(x, name=f"x @ t={int(t)}")

        return ReverseResult(x_0_hat=x, reverse_sampling_seed=seed, num_steps=num_steps)
