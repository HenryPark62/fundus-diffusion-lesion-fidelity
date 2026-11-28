"""Deterministic seeding for random, numpy, and torch.

Every experiment must record and re-apply a seed (see
``src.analysis.schema.ExperimentMetadata``). Two independent seed streams are
distinguished throughout the codebase because they answer different
questions:

- ``forward_noise_seed``: controls the corruption process (which noise is
  added at a given corruption level / log-SNR).
- ``reverse_sampling_seed``: controls stochasticity of the reverse (denoising)
  sampler, used to estimate reverse-sampling uncertainty U_F(t).

Use :func:`set_global_seed` once per run for overall reproducibility, and use
:func:`seeded_generator` to derive scoped ``torch.Generator`` objects for the
forward/reverse streams so that changing one does not perturb the other.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python, numpy, and torch RNGs and configure torch determinism.

    Args:
        seed: Non-negative integer seed.
        deterministic: If True, force deterministic (but slower) torch
            algorithms and disable cuDNN autotuning/benchmarking. Should be
            True for all logged experiments; may be set False for quick
            local iteration only.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # use_deterministic_algorithms raises for some ops without a
        # deterministic implementation; warn-only keeps runs usable while
        # still surfacing the issue.
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def seeded_generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    """Create a scoped ``torch.Generator`` for one RNG stream (forward or
    reverse), independent of the global torch RNG state."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator
