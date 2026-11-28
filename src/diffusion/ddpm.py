"""DDPM ancestral reverse sampling (Ho et al., 2020), respacing-aware.

The posterior mean/variance are computed between each consecutive pair of
*sampled* timesteps (t, t_next) — using alpha_bar at exactly those two
points, per Nichol & Dhariwal's respacing construction — rather than always
reading the original schedule's single-step beta_t/alpha_t. This is what
makes it correct for `num_steps < t_start + 1` (a subsampled trajectory,
e.g. for faster qualitative previews); it reduces exactly to the textbook
DDPM update (Ho et al. eq. 7) when every timestep is visited (t_next ==
t - 1 throughout), so unsubsampled sampling is unaffected.
"""

from __future__ import annotations

import torch

from src.diffusion.base_sampler import DiffusionSampler, ReverseResult
from src.utils.checks import check_finite
from src.utils.seed import seeded_generator


class DDPMSampler(DiffusionSampler):
    name = "ddpm"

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
            # generalized single-"hop" beta between t and t_next (== the
            # schedule's own beta_t exactly when t_next == t - 1). t_next
            # is the *less* corrupted point (smaller index, larger alpha_bar),
            # so this is alpha_bar_t / alpha_bar_{t_next} < 1, matching Ho et
            # al.'s beta_t = 1 - alpha_bar_t / alpha_bar_{t-1} with t_next
            # playing the role of "t - 1".
            beta_respaced = 1.0 - a_bar_t / a_bar_next

            x0_pred = (x - (1 - a_bar_t).sqrt() * eps_hat) / a_bar_t.sqrt()

            # q(x_{t_next} | x_t, x0_pred) posterior mean/variance (Ho et
            # al. eq. 6-7), generalized from (t, t-1) to (t, t_next)
            posterior_mean = (
                (a_bar_next.sqrt() * beta_respaced / (1 - a_bar_t)) * x0_pred
                + ((1 - beta_respaced).sqrt() * (1 - a_bar_next) / (1 - a_bar_t)) * x
            )
            posterior_variance = beta_respaced * (1 - a_bar_next) / (1 - a_bar_t)

            if int(t_next) >= 0:
                noise = torch.randn(x.shape, generator=generator).to(device)
                x = posterior_mean + posterior_variance.sqrt() * noise
            else:
                x = posterior_mean

            check_finite(x, name=f"x @ t={int(t)}")

        return ReverseResult(x_0_hat=x, reverse_sampling_seed=seed, num_steps=num_steps)
