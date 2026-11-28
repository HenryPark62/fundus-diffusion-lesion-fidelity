"""Candidate robust local lesion-vs-background contrast metrics for
Phase 0C-R, evaluated (not assumed) against the unstable mean-based
`LesionContrastRecovery` used in Phase 0C (see `metric_audit.csv`).

All operate on a single (image, lesion_mask) pair and return one signed
scalar contrast value; sign is preserved deliberately (a lesion can be
darker or brighter than its surround — MA are typically dark red dots
against a lighter background, but this is checked empirically per lesion,
never assumed) rather than folded into an absolute value, so systematic
sign reversal after reconstruction remains visible instead of hidden.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.ndimage import binary_dilation

from src.utils.checks import check_finite


def local_ring(mask: np.ndarray, dilation_px: int) -> np.ndarray:
    dilated = binary_dilation(mask, iterations=dilation_px)
    return dilated & ~mask


class RobustContrastMetric(ABC):
    name: str

    def __init__(self, ring_dilation_px: int = 6):
        self.ring_dilation_px = ring_dilation_px

    @abstractmethod
    def compute(self, image: np.ndarray, lesion_mask: np.ndarray) -> float:
        """Signed local contrast of `lesion_mask` against its ring in `image`."""


class MedianDifferenceContrast(RobustContrastMetric):
    """A: median(I_lesion) - median(I_ring). Robust to single-pixel outliers
    within the lesion or ring, unlike a mean-based difference."""

    name = "median_difference"

    def compute(self, image: np.ndarray, lesion_mask: np.ndarray) -> float:
        check_finite(image, "image")
        ring = local_ring(lesion_mask, self.ring_dilation_px)
        return float(np.median(image[lesion_mask]) - np.median(image[ring]))


class StandardizedLocalContrast(RobustContrastMetric):
    """B: (median(I_lesion) - median(I_ring)) / (MAD(I_ring) + eps) — the
    median difference expressed in units of local background variability,
    so a lesion sitting in a noisy/textured region isn't automatically
    scored as having a large contrast."""

    name = "standardized_mad"
    eps = 1e-6

    def compute(self, image: np.ndarray, lesion_mask: np.ndarray) -> float:
        check_finite(image, "image")
        ring = local_ring(lesion_mask, self.ring_dilation_px)
        ring_vals = image[ring]
        ring_median = np.median(ring_vals)
        mad = np.median(np.abs(ring_vals - ring_median))
        return float((np.median(image[lesion_mask]) - ring_median) / (mad + self.eps))


class PercentileContrast(RobustContrastMetric):
    """D: mean rank of lesion pixel values within the ring's empirical
    distribution, rescaled to [-1, 1] (0 = matches the ring's median,
    +1 = brighter than the whole ring, -1 = darker than the whole ring).
    Bounded and unitless, so it cannot blow up the way a ratio-of-small-
    numbers metric can."""

    name = "percentile_contrast"

    def compute(self, image: np.ndarray, lesion_mask: np.ndarray) -> float:
        check_finite(image, "image")
        ring = local_ring(lesion_mask, self.ring_dilation_px)
        ring_vals = np.sort(image[ring].ravel())
        if len(ring_vals) == 0:
            return float("nan")
        lesion_vals = image[lesion_mask].ravel()
        ranks = np.searchsorted(ring_vals, lesion_vals) / len(ring_vals)
        return float((ranks.mean() - 0.5) * 2.0)


def retention_ratio(value_t: float, value_baseline: float, min_abs_baseline: float = 0.05) -> float:
    """C: signed retention ratio of any of the metrics above,
    value(t) / value(t=0), computed ONLY when |value_baseline| clears
    `min_abs_baseline` — otherwise returns NaN rather than dividing by a
    near-zero, unstable denominator (the exact failure mode that made the
    Phase 0C contrast-retention metric erratic)."""
    if abs(value_baseline) < min_abs_baseline:
        return float("nan")
    return value_t / value_baseline
