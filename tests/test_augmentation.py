import numpy as np

from src.data.augmentation import AugmentationConfig, apply_augmentation


def _image_and_mask():
    image = (np.random.default_rng(0).random((40, 60, 3)) * 255).astype(np.uint8)
    mask = np.zeros((40, 60), dtype=np.uint8)
    mask[15:20, 25:30] = 1
    return image, mask


def test_disabled_augmentation_is_a_no_op():
    image, mask = _image_and_mask()
    rng = np.random.default_rng(0)
    out_image, out_mask, params = apply_augmentation(image, AugmentationConfig(enabled=False), rng, mask=mask)
    assert np.array_equal(out_image, image)
    assert np.array_equal(out_mask, mask)
    assert params["flip"] is False and params["rotation_degrees"] == 0.0


def test_augmentation_preserves_shape_and_dtype():
    image, mask = _image_and_mask()
    rng = np.random.default_rng(1)
    out_image, out_mask, _ = apply_augmentation(image, AugmentationConfig(), rng, mask=mask)
    assert out_image.shape == image.shape and out_image.dtype == image.dtype
    assert out_mask.shape == mask.shape and out_mask.dtype == mask.dtype


def test_image_and_mask_receive_identical_transform():
    """The same flip/rotation draw must be applied to both, so a lesion
    that was under the mask before augmentation is still under the mask
    (at the transformed location) after augmentation."""
    image, mask = _image_and_mask()
    # put a distinctive marker in the image exactly where the mask is
    image = image.copy()
    image[15:20, 25:30] = [255, 0, 0]

    rng = np.random.default_rng(42)
    out_image, out_mask, params = apply_augmentation(image, AugmentationConfig(max_rotation_degrees=0), rng, mask=mask)

    marker_pixels = np.all(out_image == [255, 0, 0], axis=-1)
    mask_pixels = out_mask.astype(bool)
    # with zero rotation, only a flip may occur, which is exactly
    # reversible/alignable between image and mask
    assert np.array_equal(marker_pixels, mask_pixels)


def test_augmentation_without_mask_still_returns_none_mask():
    image, _ = _image_and_mask()
    rng = np.random.default_rng(0)
    out_image, out_mask, _ = apply_augmentation(image, AugmentationConfig(), rng, mask=None)
    assert out_mask is None
    assert out_image.shape == image.shape
