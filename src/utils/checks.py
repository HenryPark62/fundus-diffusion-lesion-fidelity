"""Sanity checks for tensors/arrays and image inputs.

These are called at data-loading time and after any numerically sensitive
step (forward corruption, reverse sampling, metric computation) so that a
corrupted sample or a diverged sampler fails loudly at its source rather
than silently propagating into aggregate results.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.utils.exceptions import DataCorruptionError, NaNInfError


def check_finite(x: torch.Tensor | np.ndarray, name: str = "tensor") -> None:
    """Raise :class:`NaNInfError` if ``x`` contains any NaN or Inf values."""
    if isinstance(x, torch.Tensor):
        has_nan = torch.isnan(x).any().item()
        has_inf = torch.isinf(x).any().item()
    elif isinstance(x, np.ndarray):
        has_nan = bool(np.isnan(x).any())
        has_inf = bool(np.isinf(x).any())
    else:
        raise TypeError(f"check_finite expects a torch.Tensor or np.ndarray, got {type(x)}")

    if has_nan or has_inf:
        raise NaNInfError(
            f"'{name}' contains {'NaN' if has_nan else ''}"
            f"{' and ' if has_nan and has_inf else ''}"
            f"{'Inf' if has_inf else ''} values"
        )


def check_image_array(
    image: np.ndarray,
    name: str = "image",
    expected_ndim: tuple[int, ...] = (2, 3),
    min_size: int = 1,
) -> None:
    """Validate a raw loaded image array before it enters the pipeline.

    Checks shape rank, non-empty spatial dims, and finiteness. Deliberately
    does not check exact dtype/range here — that is dataset-specific and
    handled by preprocessing.
    """
    if not isinstance(image, np.ndarray):
        raise DataCorruptionError(f"'{name}' is not a numpy array (got {type(image)})")
    if image.ndim not in expected_ndim:
        raise DataCorruptionError(
            f"'{name}' has unexpected ndim={image.ndim} (expected one of {expected_ndim})"
        )
    if image.size == 0 or min(image.shape[:2]) < min_size:
        raise DataCorruptionError(f"'{name}' has degenerate spatial shape {image.shape}")
    check_finite(image, name=name)


def check_metadata_fields(record: dict[str, Any], required_fields: list[str]) -> None:
    """Raise :class:`DataCorruptionError` if any required metadata field is
    missing or None on a manifest/annotation record."""
    missing = [f for f in required_fields if record.get(f) is None]
    if missing:
        raise DataCorruptionError(f"Record missing required fields {missing}: {record}")
