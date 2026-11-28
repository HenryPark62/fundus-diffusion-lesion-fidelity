"""Phase 1A: deterministic, non-learned contrast-counterfactual construction
for a single lesion within an otherwise-untouched image.

Given a fixed lesion mask, this module estimates a smooth local background
field from the surrounding ring (a low-order polynomial fit — "the
simplest method that preserves local retinal illumination structure", per
the Phase 1A brief; explicitly NOT a learned generative inpainting model),
then rescales the lesion's contrast against that background by a
continuous factor `lambda`, feathering the edit across a thin boundary
band so no cut-and-paste seam is introduced. The lesion mask itself is
never touched — area, shape, and centroid are invariant by construction,
not something this module needs to re-measure.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, sobel

from src.metrics.global_metrics import SSIM
from src.metrics.robust_contrast import local_ring


def estimate_background_field(image: np.ndarray, lesion_mask: np.ndarray, ring_dilation_px: int = 6) -> np.ndarray:
    """Smooth local background field B(p), estimated once per lesion by a
    deterministic least-squares polynomial fit (degree adaptively 0/1/2,
    based on how many ring pixels are available) to the ring surrounding
    `lesion_mask`, then evaluated everywhere (only the lesion + blend band
    is ever read from it). Ring coordinates are centered and scaled before
    fitting purely for numerical conditioning; this does not change the
    fitted surface's shape."""
    ring = local_ring(lesion_mask, ring_dilation_px)
    ring_rows, ring_cols = np.where(ring)
    n_ring = len(ring_rows)
    height, width = image.shape[:2]

    if n_ring == 0:
        fallback = float(image[lesion_mask].mean()) if lesion_mask.any() else float(image.mean())
        return np.full_like(image, fallback, dtype=np.float64).astype(image.dtype)

    degree = 2 if n_ring >= 30 else (1 if n_ring >= 10 else 0)
    center_r, center_c = float(ring_rows.mean()), float(ring_cols.mean())
    scale = max(ring_dilation_px * 4.0, 1.0)

    def _design(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        r = (rows - center_r) / scale
        c = (cols - center_c) / scale
        terms = [np.ones_like(r)]
        if degree >= 1:
            terms += [r, c]
        if degree >= 2:
            terms += [r * r, c * c, r * c]
        return np.stack(terms, axis=-1)

    design_ring = _design(ring_rows.astype(np.float64), ring_cols.astype(np.float64))
    grid_rows, grid_cols = np.indices((height, width))
    design_full = _design(grid_rows.ravel().astype(np.float64), grid_cols.ravel().astype(np.float64))

    n_channels = image.shape[2] if image.ndim == 3 else 1
    image_ch = image if image.ndim == 3 else image[..., None]
    background = np.empty((height, width, n_channels), dtype=np.float64)
    for ch in range(n_channels):
        values = image_ch[ring_rows, ring_cols, ch].astype(np.float64)
        coef, *_ = np.linalg.lstsq(design_ring, values, rcond=None)
        background[..., ch] = (design_full @ coef).reshape(height, width)

    background = background if image.ndim == 3 else background[..., 0]
    return background.astype(image.dtype)


def feather_alpha(lesion_mask: np.ndarray, blend_width_px: int = 2) -> np.ndarray:
    """Smooth [0, 1] blend weight: 1.0 deep inside the lesion, 0.0 well
    outside it, ramping linearly across a `2 * blend_width_px`-wide band
    straddling the mask boundary — so the counterfactual edit never
    produces a hard cut-and-paste edge."""
    d_in = distance_transform_edt(lesion_mask)
    d_out = distance_transform_edt(~lesion_mask)
    signed_distance = d_in - d_out  # positive inside, negative outside
    alpha = (signed_distance + blend_width_px) / (2.0 * blend_width_px)
    return np.clip(alpha, 0.0, 1.0)


def construct_counterfactual(
    image: np.ndarray, lesion_mask: np.ndarray, lam: float,
    ring_dilation_px: int = 6, blend_width_px: int = 2,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """I_cf(p) = B(p) + lambda * [I(p) - B(p)] inside the lesion, feathered
    to the identity outside it. At lambda=1.0 this is an exact identity
    (`modified == image` everywhere, by construction), which doubles as a
    built-in sanity check that the counterfactual pipeline introduces zero
    change when no change is requested. Returns (counterfactual_image,
    background_field)."""
    background = estimate_background_field(image, lesion_mask, ring_dilation_px)
    modified = background.astype(np.float64) + lam * (image.astype(np.float64) - background.astype(np.float64))
    alpha = feather_alpha(lesion_mask, blend_width_px)
    alpha = alpha[..., None] if image.ndim == 3 else alpha
    counterfactual = alpha * modified + (1.0 - alpha) * image.astype(np.float64)
    counterfactual = np.clip(counterfactual, value_range[0], value_range[1])
    return counterfactual.astype(image.dtype), background


def counterfactual_qc_metrics(
    original_image: np.ndarray, cf_image: np.ndarray, lesion_mask: np.ndarray,
    blend_width_px: int = 2, exclusion_margin_px: int = 2,
) -> dict:
    """Verifies the edit stayed local: the maximum pixel perturbation well
    outside the lesion+blend band (should be exactly 0.0, since those
    pixels are never touched by construction), SSIM computed with the
    lesion neighborhood blanked out identically in both images (isolates
    "did anything else change"), and an approximate boundary-artifact
    score (ratio of edge-gradient energy in a thin band straddling the
    mask boundary, ~1.0 = no new high-frequency seam)."""
    exclusion_iters = blend_width_px + exclusion_margin_px
    dilated = binary_dilation(lesion_mask, iterations=exclusion_iters)
    outside_region = ~dilated

    diff = cf_image.astype(np.float64) - original_image.astype(np.float64)
    max_outside_perturbation = float(np.max(np.abs(diff[outside_region]))) if outside_region.any() else float("nan")

    masked_original = original_image.astype(np.float64).copy()
    masked_cf = cf_image.astype(np.float64).copy()
    masked_original[dilated] = 0.0
    masked_cf[dilated] = 0.0
    ssim_outside_lesion = SSIM(data_range=2.0).compute(masked_cf, masked_original)

    band = binary_dilation(lesion_mask, iterations=blend_width_px + 1) & ~binary_erosion(lesion_mask, iterations=blend_width_px + 1)

    def _gradient_energy(img: np.ndarray, region: np.ndarray) -> float:
        gray = img.mean(axis=-1) if img.ndim == 3 else img
        magnitude = np.hypot(sobel(gray, axis=0), sobel(gray, axis=1))
        return float(magnitude[region].mean()) if region.any() else float("nan")

    grad_cf, grad_original = _gradient_energy(cf_image, band), _gradient_energy(original_image, band)
    boundary_artifact_score = (grad_cf / grad_original) if (np.isfinite(grad_original) and grad_original > 1e-8) else float("nan")

    return {
        "max_outside_perturbation": max_outside_perturbation,
        "ssim_outside_lesion": ssim_outside_lesion,
        "boundary_artifact_score": boundary_artifact_score,
    }


def check_lesion_eligibility(
    lesion_mask: np.ndarray, forbidden_mask_other_lesions: np.ndarray, fov_mask: np.ndarray,
    control_box: tuple[int, int, int, int] | None, ring_dilation_px: int = 6,
    min_ring_pixels_in_fov: int = 20, max_other_lesion_ring_fraction: float = 0.5,
) -> tuple[bool, str]:
    """Preregistered exclusion criteria (frozen before any reconstruction
    outcome is examined): the ring must have enough in-FOV pixels to fit a
    stable background field, must not be mostly occupied by a different
    annotated lesion, and a valid matched control ROI must exist (reusing
    Phase 0E's control-sampling algorithm unchanged)."""
    ring = local_ring(lesion_mask, ring_dilation_px)
    n_ring = int(ring.sum())
    n_ring_in_fov = int((ring & fov_mask).sum())
    if n_ring_in_fov < min_ring_pixels_in_fov:
        return False, "insufficient_ring_pixels_in_fov"

    fraction_other = float((ring & forbidden_mask_other_lesions).sum()) / max(n_ring, 1)
    if fraction_other > max_other_lesion_ring_fraction:
        return False, "ring_dominated_by_other_lesion"

    if control_box is None:
        return False, "no_valid_control_roi"

    return True, "eligible"
