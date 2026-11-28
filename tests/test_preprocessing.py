import numpy as np
import pytest

from src.data.preprocessing import (
    PreprocessingConfig,
    compute_geometry,
    count_clipped_lesion_pixels,
    preprocess_image,
    preprocess_mask,
)


def _fundus_like_image(height=200, width=400, fov_margin=20) -> np.ndarray:
    """A synthetic non-square 'fundus': a bright rectangle (the visible FOV)
    on a black background, so FOV cropping has something real to find."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[fov_margin:height - fov_margin, fov_margin:width - fov_margin] = 200
    return image


def test_geometry_preserves_aspect_ratio_in_pad_mode():
    image = _fundus_like_image(height=200, width=400)
    config = PreprocessingConfig(image_size=128, fov_crop=True, resize_mode="pad")
    geometry = compute_geometry(image, config)

    crop_h = geometry.fov_bottom - geometry.fov_top
    crop_w = geometry.fov_right - geometry.fov_left
    assert geometry.resized_width / geometry.resized_height == pytest.approx(crop_w / crop_h, rel=0.02)
    assert max(geometry.resized_height, geometry.resized_width) == config.image_size


def test_pad_mode_output_is_square_and_letterboxed():
    image = _fundus_like_image(height=200, width=400)
    config = PreprocessingConfig(image_size=128, fov_crop=True, resize_mode="pad")
    processed, geometry = preprocess_image(image, config)
    assert processed.shape[:2] == (128, 128)
    # a non-square crop letterboxed into a square must pad somewhere
    assert geometry.pad_top > 0 or geometry.pad_left > 0


def test_stretch_mode_distorts_to_exact_square_no_padding():
    image = _fundus_like_image(height=200, width=400)
    config = PreprocessingConfig(image_size=128, fov_crop=True, resize_mode="stretch")
    processed, geometry = preprocess_image(image, config)
    assert processed.shape[:2] == (128, 128)
    assert geometry.pad_top == 0 and geometry.pad_left == 0
    assert geometry.resized_height == 128 and geometry.resized_width == 128


def test_image_and_mask_share_identical_geometry_and_stay_aligned():
    image = _fundus_like_image(height=200, width=400)
    mask = np.zeros((200, 400), dtype=np.uint8)
    mask[100:105, 250:255] = 1  # a small lesion blob, off-center

    config = PreprocessingConfig(image_size=128, fov_crop=True, resize_mode="pad")
    processed_image, geometry = preprocess_image(image, config)
    processed_mask = preprocess_mask(mask, geometry)

    assert processed_mask.shape == processed_image.shape[:2]
    assert processed_mask.sum() > 0  # lesion survived the transform


def test_mask_preprocessing_never_introduces_soft_values():
    image = _fundus_like_image()
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[50:60, 50:60] = 1
    config = PreprocessingConfig(image_size=100, resize_mode="pad")
    _, geometry = preprocess_image(image, config)
    processed_mask = preprocess_mask(mask, geometry)
    assert set(np.unique(processed_mask).tolist()) <= {0, 1}


def test_geometry_is_deterministic_given_same_inputs():
    image = _fundus_like_image()
    config = PreprocessingConfig(image_size=64, resize_mode="pad")
    geometry_a = compute_geometry(image, config)
    geometry_b = compute_geometry(image, config)
    assert geometry_a == geometry_b


def test_fov_crop_does_not_clip_lesions_inside_the_visible_field():
    image = _fundus_like_image(height=200, width=400, fov_margin=20)
    mask = np.zeros((200, 400), dtype=np.uint8)
    mask[100:110, 200:210] = 1  # well inside the bright FOV region
    config = PreprocessingConfig(image_size=64, fov_crop=True)
    geometry = compute_geometry(image, config)
    assert count_clipped_lesion_pixels(mask, geometry) == 0


def test_fov_crop_flags_lesion_pixels_outside_the_visible_field():
    image = _fundus_like_image(height=200, width=400, fov_margin=20)
    mask = np.zeros((200, 400), dtype=np.uint8)
    mask[0:5, 0:5] = 1  # inside the black margin, outside the FOV bbox
    config = PreprocessingConfig(image_size=64, fov_crop=True)
    geometry = compute_geometry(image, config)
    assert count_clipped_lesion_pixels(mask, geometry) > 0


def test_invalid_resize_mode_rejected():
    with pytest.raises(ValueError):
        PreprocessingConfig(resize_mode="bogus")


def test_normalize_range_is_respected():
    image = _fundus_like_image()
    config = PreprocessingConfig(image_size=32, normalize_range=(0.0, 1.0))
    processed, _ = preprocess_image(image, config)
    assert processed.min() >= 0.0 - 1e-5
    assert processed.max() <= 1.0 + 1e-5
