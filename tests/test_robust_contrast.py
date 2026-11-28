import numpy as np
import pytest

from src.metrics.robust_contrast import (
    MedianDifferenceContrast,
    PercentileContrast,
    StandardizedLocalContrast,
    local_ring,
    retention_ratio,
)


def _image_with_lesion(lesion_value=0.8, background_value=0.3, shape=(40, 40), lesion_box=(18, 22, 18, 22)):
    image = np.full(shape, background_value, dtype=np.float32)
    t, b, l, r = lesion_box
    mask = np.zeros(shape, dtype=bool)
    mask[t:b, l:r] = True
    image[mask] = lesion_value
    return image, mask


def test_local_ring_excludes_the_lesion_itself():
    _, mask = _image_with_lesion()
    ring = local_ring(mask, dilation_px=3)
    assert not (ring & mask).any()
    assert ring.any()


def test_median_difference_contrast_sign_matches_brighter_lesion():
    image, mask = _image_with_lesion(lesion_value=0.9, background_value=0.2)
    contrast = MedianDifferenceContrast().compute(image, mask)
    assert contrast > 0


def test_median_difference_contrast_sign_matches_darker_lesion():
    image, mask = _image_with_lesion(lesion_value=0.1, background_value=0.6)
    contrast = MedianDifferenceContrast().compute(image, mask)
    assert contrast < 0


def test_median_difference_zero_when_lesion_matches_background():
    image, mask = _image_with_lesion(lesion_value=0.5, background_value=0.5)
    assert MedianDifferenceContrast().compute(image, mask) == pytest.approx(0.0)


def test_median_difference_robust_to_single_outlier_pixel():
    image, mask = _image_with_lesion(lesion_value=0.5, background_value=0.5)
    # one wild outlier pixel inside the lesion must not move the median much
    rows, cols = np.where(mask)
    image[rows[0], cols[0]] = 50.0
    contrast = MedianDifferenceContrast().compute(image, mask)
    assert abs(contrast) < 0.1


def test_standardized_contrast_scales_inversely_with_background_variability():
    rng = np.random.default_rng(0)
    quiet_image, mask = _image_with_lesion(lesion_value=0.7, background_value=0.5)
    noisy_image = quiet_image.copy()
    ring = local_ring(mask, dilation_px=6)
    noisy_image[ring] += rng.normal(0, 0.2, size=ring.sum())

    quiet_score = StandardizedLocalContrast().compute(quiet_image, mask)
    noisy_score = StandardizedLocalContrast().compute(noisy_image, mask)
    assert abs(quiet_score) > abs(noisy_score)


def test_standardized_contrast_handles_zero_variance_ring_without_error():
    image, mask = _image_with_lesion(lesion_value=0.9, background_value=0.5)
    score = StandardizedLocalContrast().compute(image, mask)
    assert np.isfinite(score)


def test_percentile_contrast_is_bounded():
    image, mask = _image_with_lesion(lesion_value=100.0, background_value=0.0)
    score = PercentileContrast().compute(image, mask)
    assert -1.0 <= score <= 1.0


def test_percentile_contrast_near_zero_for_lesion_matching_background_median():
    rng = np.random.default_rng(1)
    image = rng.normal(0.5, 0.05, size=(40, 40)).astype(np.float32)
    mask = np.zeros((40, 40), dtype=bool)
    mask[18:22, 18:22] = True
    image[mask] = 0.5  # exactly the background's central tendency
    score = PercentileContrast().compute(image, mask)
    assert abs(score) < 0.3


def test_retention_ratio_normal_case():
    assert retention_ratio(0.5, 1.0) == pytest.approx(0.5)


def test_retention_ratio_returns_nan_for_near_zero_denominator():
    result = retention_ratio(0.5, 0.001)
    assert np.isnan(result)


def test_retention_ratio_sign_preserved():
    assert retention_ratio(-0.5, 1.0) == pytest.approx(-0.5)
    assert retention_ratio(0.5, -1.0) == pytest.approx(-0.5)
