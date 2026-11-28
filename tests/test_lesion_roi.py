import numpy as np
import pytest

from src.analysis.lesion_roi import compute_fov_validity_mask, extract_lesion_components, sample_control_roi
from src.data.preprocessing import PreprocessingConfig


def _synthetic_fundus(height=300, width=400, margin=20):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[margin:height - margin, margin:width - margin] = 150
    return image


def test_extract_lesion_components_finds_all_components():
    image = _synthetic_fundus()
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[100:103, 150:153] = 1
    mask[200:230, 300:330] = 1  # bigger, should survive resize more robustly

    config = PreprocessingConfig(image_size=64, fov_crop=True)
    components, geometry = extract_lesion_components("img", mask, image, config, roi_padding=4)
    assert len(components) == 2
    assert {c.original_label for c in components} == {1, 2}


def test_excluded_components_have_no_processed_mask_but_are_reported():
    image = _synthetic_fundus()
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[100, 150] = 1  # single pixel, very likely to vanish at low resolution

    config = PreprocessingConfig(image_size=16, fov_crop=True)
    components, _ = extract_lesion_components("img", mask, image, config, roi_padding=4)
    assert len(components) == 1
    component = components[0]
    if component.excluded:
        assert component.exclusion_reason == "vanished_after_resize"
        assert component.processed_mask is None
        assert component.roi_bbox is None
    assert component.original_area_px == 1  # never silently altered


def test_roi_bbox_is_padded_and_clipped_to_image_bounds():
    image = _synthetic_fundus()
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[0:2, 0:2] = 1  # corner lesion, forces clipping

    config = PreprocessingConfig(image_size=64, fov_crop=False)  # no crop, so corner maps predictably
    components, _ = extract_lesion_components("img", mask, image, config, roi_padding=10)
    component = components[0]
    if not component.excluded:
        top, bottom, left, right = component.roi_bbox
        assert top >= 0 and left >= 0
        assert bottom <= 64 and right <= 64


def test_original_area_and_centroid_are_correct():
    image = _synthetic_fundus()
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[100:105, 150:155] = 1  # 5x5 = 25 pixels, centroid at (102, 152)

    config = PreprocessingConfig(image_size=64, fov_crop=True)
    components, _ = extract_lesion_components("img", mask, image, config, roi_padding=4)
    component = components[0]
    assert component.original_area_px == 25
    assert component.original_centroid_rc == pytest.approx((102.0, 152.0))


def test_fov_validity_mask_excludes_black_padding():
    image = _synthetic_fundus(margin=20)
    config = PreprocessingConfig(image_size=64, fov_crop=True, resize_mode="pad")
    from src.data.preprocessing import compute_geometry
    geometry = compute_geometry(image, config)
    fov = compute_fov_validity_mask(image, geometry)
    assert fov.dtype == bool
    assert fov.any()
    assert not fov.all()  # some padding/corner region must be excluded


def test_sample_control_roi_never_overlaps_forbidden_mask():
    rng = np.random.default_rng(0)
    reference = np.random.default_rng(1).random((64, 64))
    forbidden = np.zeros((64, 64), dtype=bool)
    forbidden[30:34, 30:34] = True
    fov = np.ones((64, 64), dtype=bool)

    box = sample_control_roi((6, 6), reference, forbidden, fov, target_intensity=0.5, rng=rng)
    assert box is not None
    top, bottom, left, right = box
    assert not forbidden[top:bottom, left:right].any()


def test_sample_control_roi_stays_within_fov():
    rng = np.random.default_rng(0)
    reference = np.random.default_rng(1).random((64, 64))
    forbidden = np.zeros((64, 64), dtype=bool)
    fov = np.zeros((64, 64), dtype=bool)
    fov[20:44, 20:44] = True  # only a small valid region

    box = sample_control_roi((6, 6), reference, forbidden, fov, target_intensity=0.5, rng=rng)
    assert box is not None
    top, bottom, left, right = box
    assert fov[top:bottom, left:right].all()


def test_sample_control_roi_returns_none_when_impossible():
    rng = np.random.default_rng(0)
    reference = np.random.default_rng(1).random((64, 64))
    forbidden = np.ones((64, 64), dtype=bool)  # everything forbidden
    fov = np.ones((64, 64), dtype=bool)

    box = sample_control_roi((6, 6), reference, forbidden, fov, target_intensity=0.5, rng=rng, max_attempts=20)
    assert box is None


def test_sample_control_roi_is_reproducible_with_same_seed():
    reference = np.random.default_rng(1).random((64, 64))
    forbidden = np.zeros((64, 64), dtype=bool)
    forbidden[30:34, 30:34] = True
    fov = np.ones((64, 64), dtype=bool)

    box_a = sample_control_roi((6, 6), reference, forbidden, fov, 0.5, rng=np.random.default_rng(42))
    box_b = sample_control_roi((6, 6), reference, forbidden, fov, 0.5, rng=np.random.default_rng(42))
    assert box_a == box_b


def test_sample_control_roi_prefers_intensity_matched_candidate():
    reference = np.zeros((64, 64))
    reference[:, :32] = 0.1   # dark half
    reference[:, 32:] = 0.9   # bright half
    forbidden = np.zeros((64, 64), dtype=bool)
    fov = np.ones((64, 64), dtype=bool)

    rng = np.random.default_rng(123)
    box = sample_control_roi((4, 4), reference, forbidden, fov, target_intensity=0.9, rng=rng, n_candidates_to_compare=40)
    top, bottom, left, right = box
    assert reference[top:bottom, left:right].mean() > 0.5  # landed in the bright half
