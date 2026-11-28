"""Tests for Phase 1A counterfactual construction: deterministic background
estimation, lambda scaling, lesion-mask/area invariance, outside-lesion
invariance, boundary blending, achieved-contrast tracking, and the
preregistered eligibility criteria. Uses synthetic fixtures — no dataset or
checkpoint required.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis.counterfactual import (
    check_lesion_eligibility,
    construct_counterfactual,
    counterfactual_qc_metrics,
    estimate_background_field,
    feather_alpha,
)
from src.metrics.robust_contrast import MedianDifferenceContrast


def _flat_image_with_blob(bg_value=0.0, lesion_value=0.4, size=64, box=(28, 36, 28, 36)):
    image = np.full((size, size, 3), bg_value, dtype=np.float64)
    mask = np.zeros((size, size), dtype=bool)
    t, b, l, r = box
    mask[t:b, l:r] = True
    image[mask] = lesion_value
    return image, mask


# --- deterministic background-field estimation ---


def test_background_field_matches_flat_surround():
    image, mask = _flat_image_with_blob(bg_value=0.2, lesion_value=0.6)
    background = estimate_background_field(image, mask, ring_dilation_px=6)
    assert background[mask].mean() == pytest.approx(0.2, abs=1e-6)


def test_background_field_is_deterministic():
    image, mask = _flat_image_with_blob()
    b1 = estimate_background_field(image, mask, ring_dilation_px=6)
    b2 = estimate_background_field(image, mask, ring_dilation_px=6)
    np.testing.assert_array_equal(b1, b2)


def test_background_field_follows_a_gradient_surround():
    """A smoothly varying (not flat) background should be tracked by the
    polynomial fit, not collapsed to a single constant."""
    size = 80
    row_grad = np.linspace(-0.3, 0.3, size)[:, None]
    image = np.broadcast_to(row_grad, (size, size))[:, :, None].repeat(3, axis=2).astype(np.float64).copy()
    mask = np.zeros((size, size), dtype=bool)
    mask[35:45, 35:45] = True
    image[mask] = 0.9  # lesion much brighter than the local gradient background

    background = estimate_background_field(image, mask, ring_dilation_px=6)
    # background under the lesion should track the local gradient value, not the flat lesion value
    local_expected = row_grad[40, 0]
    assert abs(background[40, 40, 0] - local_expected) < 0.15


# --- lambda scaling / achieved contrast ---


def test_construct_counterfactual_is_identity_at_lambda_one():
    image, mask = _flat_image_with_blob(bg_value=0.1, lesion_value=0.5)
    cf, _ = construct_counterfactual(image, mask, lam=1.0, ring_dilation_px=6, blend_width_px=2)
    np.testing.assert_allclose(cf, image, atol=1e-8)


@pytest.mark.parametrize("lam", [0.25, 0.5, 1.5, 2.0])
def test_achieved_contrast_scales_with_lambda(lam):
    image, mask = _flat_image_with_blob(bg_value=0.0, lesion_value=0.4)
    original_contrast = MedianDifferenceContrast(ring_dilation_px=6).compute(image, mask)
    cf, _ = construct_counterfactual(image, mask, lam=lam, ring_dilation_px=6, blend_width_px=1)
    achieved_contrast = MedianDifferenceContrast(ring_dilation_px=6).compute(cf, mask)
    assert achieved_contrast == pytest.approx(lam * original_contrast, rel=0.05)


def test_achieved_contrast_is_monotonic_in_lambda():
    image, mask = _flat_image_with_blob(bg_value=0.0, lesion_value=0.4)
    lambdas = [0.25, 0.75, 1.0, 1.5, 2.0]
    contrasts = [MedianDifferenceContrast(ring_dilation_px=6).compute(
        construct_counterfactual(image, mask, lam=lam, ring_dilation_px=6, blend_width_px=1)[0], mask) for lam in lambdas]
    assert all(a < b for a, b in zip(contrasts, contrasts[1:]))


def test_reducing_lambda_below_one_reduces_contrast_magnitude():
    image, mask = _flat_image_with_blob(bg_value=0.0, lesion_value=0.4)
    cf_low, _ = construct_counterfactual(image, mask, lam=0.25, ring_dilation_px=6, blend_width_px=1)
    contrast_low = MedianDifferenceContrast(ring_dilation_px=6).compute(cf_low, mask)
    original_contrast = MedianDifferenceContrast(ring_dilation_px=6).compute(image, mask)
    assert abs(contrast_low) < abs(original_contrast)


# --- lesion-mask / area invariance (guaranteed by construction: the mask is never touched) ---


def test_mask_object_is_never_mutated_by_construction():
    image, mask = _flat_image_with_blob()
    mask_before = mask.copy()
    construct_counterfactual(image, mask, lam=1.7, ring_dilation_px=6, blend_width_px=2)
    np.testing.assert_array_equal(mask, mask_before)


# --- outside-lesion invariance / boundary blending ---


def test_pixels_far_outside_lesion_are_bit_identical():
    image, mask = _flat_image_with_blob(bg_value=0.1, lesion_value=0.5, size=64, box=(28, 36, 28, 36))
    cf, _ = construct_counterfactual(image, mask, lam=1.8, ring_dilation_px=6, blend_width_px=2)
    far_region = np.ones_like(mask)
    far_region[15:49, 15:49] = False  # generously excludes lesion + ring + blend band
    np.testing.assert_array_equal(cf[far_region], image[far_region])


def test_feather_alpha_is_one_inside_and_zero_far_outside():
    mask = np.zeros((40, 40), dtype=bool)
    mask[15:25, 15:25] = True
    alpha = feather_alpha(mask, blend_width_px=2)
    assert alpha[20, 20] == pytest.approx(1.0)  # deep interior
    assert alpha[0, 0] == pytest.approx(0.0)  # far exterior
    assert 0.0 < alpha[15, 20] < 1.0 or alpha[14, 20] < alpha[16, 20] + 1e-9  # a transition exists near the boundary


def test_qc_max_outside_perturbation_is_zero():
    image, mask = _flat_image_with_blob(bg_value=0.1, lesion_value=0.5)
    cf, _ = construct_counterfactual(image, mask, lam=1.6, ring_dilation_px=6, blend_width_px=2)
    qc = counterfactual_qc_metrics(image, cf, mask, blend_width_px=2, exclusion_margin_px=2)
    assert qc["max_outside_perturbation"] == pytest.approx(0.0, abs=1e-8)


def test_qc_ssim_outside_lesion_is_near_one_when_only_lesion_changed():
    image, mask = _flat_image_with_blob(bg_value=0.1, lesion_value=0.5, size=96, box=(40, 56, 40, 56))
    cf, _ = construct_counterfactual(image, mask, lam=1.6, ring_dilation_px=6, blend_width_px=2)
    qc = counterfactual_qc_metrics(image, cf, mask, blend_width_px=2, exclusion_margin_px=2)
    assert qc["ssim_outside_lesion"] > 0.99


def test_qc_boundary_artifact_score_near_one_at_identity_lambda():
    image, mask = _flat_image_with_blob(bg_value=0.1, lesion_value=0.5)
    cf, _ = construct_counterfactual(image, mask, lam=1.0, ring_dilation_px=6, blend_width_px=2)
    qc = counterfactual_qc_metrics(image, cf, mask, blend_width_px=2)
    assert qc["boundary_artifact_score"] == pytest.approx(1.0, abs=1e-6)


# --- eligibility criteria (preregistered exclusion rules) ---


def test_eligibility_flags_insufficient_ring_pixels():
    mask = np.zeros((20, 20), dtype=bool)
    mask[0:2, 0:2] = True  # in the corner, so its ring is mostly outside the small image / FOV
    forbidden_other = np.zeros_like(mask)
    fov = np.zeros_like(mask)
    fov[5:15, 5:15] = True  # FOV excludes the lesion's corner entirely
    eligible, reason = check_lesion_eligibility(mask, forbidden_other, fov, control_box=(0, 2, 0, 2))
    assert not eligible
    assert reason == "insufficient_ring_pixels_in_fov"


def test_eligibility_flags_ring_dominated_by_other_lesion():
    mask = np.zeros((40, 40), dtype=bool)
    mask[18:22, 18:22] = True
    fov = np.ones_like(mask)
    other = np.zeros_like(mask)
    other[10:30, 10:30] = True  # a big neighboring lesion whose mask covers most of the ring
    other[18:22, 18:22] = False  # (excluding the lesion's own pixels)
    eligible, reason = check_lesion_eligibility(mask, other, fov, control_box=(0, 4, 0, 4))
    assert not eligible
    assert reason == "ring_dominated_by_other_lesion"


def test_eligibility_flags_missing_control_roi():
    mask = np.zeros((40, 40), dtype=bool)
    mask[15:25, 15:25] = True
    fov = np.ones_like(mask)
    other = np.zeros_like(mask)
    eligible, reason = check_lesion_eligibility(mask, other, fov, control_box=None)
    assert not eligible
    assert reason == "no_valid_control_roi"


def test_eligibility_passes_when_all_criteria_met():
    mask = np.zeros((40, 40), dtype=bool)
    mask[15:25, 15:25] = True
    fov = np.ones_like(mask)
    other = np.zeros_like(mask)
    eligible, reason = check_lesion_eligibility(mask, other, fov, control_box=(0, 10, 0, 10))
    assert eligible
    assert reason == "eligible"
