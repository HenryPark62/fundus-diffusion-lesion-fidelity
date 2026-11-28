"""Lesion-level ROI extraction and matched non-lesion control ROI sampling
for Phase 0C.

Connected-component identification reuses the exact same method as the
Phase 0B resolution audit (`scipy.ndimage.label` +
`src.data.preprocessing.resize_label_map`), so "the same lesion" means the
same thing in both phases: a component is tracked from its original-
resolution label through to the processed (256x256) resolution by
relabeling with nearest-neighbor interpolation, which never blends two
labels together. A component that has zero surviving pixels after resize
is recorded as `excluded`, never silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from src.data.preprocessing import Geometry, PreprocessingConfig, apply_mask_geometry, compute_geometry, resize_label_map


@dataclass(frozen=True)
class LesionComponent:
    image_id: str
    lesion_id: str
    original_label: int
    original_area_px: int
    original_centroid_rc: tuple[float, float]
    excluded: bool
    exclusion_reason: str | None
    processed_area_px: int | None = None
    processed_centroid_rc: tuple[float, float] | None = None
    processed_mask: np.ndarray | None = None
    roi_bbox: tuple[int, int, int, int] | None = None  # (top, bottom, left, right), half-open


def compute_fov_validity_mask(raw_image: np.ndarray, geometry: Geometry, threshold: int = 10) -> np.ndarray:
    """Boolean (256, 256)-shaped mask of pixels that are inside the visible
    fundus field of view (not black letterbox padding or the black corners
    outside the circular fundus), using the same brightness threshold as
    the FOV crop itself and the same geometry as the paired image/mask, so
    it aligns pixel-for-pixel with `x0`/`xhat0`."""
    gray = raw_image.mean(axis=-1) if raw_image.ndim == 3 else raw_image
    raw_fov = (gray > threshold).astype(np.uint8)
    return apply_mask_geometry(raw_fov, geometry).astype(bool)


def _pad_and_clip_bbox(
    rows: np.ndarray, cols: np.ndarray, padding: int, image_shape: tuple[int, int]
) -> tuple[int, int, int, int]:
    top = max(int(rows.min()) - padding, 0)
    bottom = min(int(rows.max()) + padding + 1, image_shape[0])
    left = max(int(cols.min()) - padding, 0)
    right = min(int(cols.max()) + padding + 1, image_shape[1])
    return top, bottom, left, right


def extract_lesion_components(
    image_id: str,
    raw_mask: np.ndarray,
    raw_image: np.ndarray,
    preprocessing_config: PreprocessingConfig,
    roi_padding: int = 6,
) -> tuple[list[LesionComponent], Geometry]:
    """Identify every MA connected component in `raw_mask`, determine
    whether it survives the Phase 0B/0C preprocessing geometry, and (for
    survivors) compute its processed-resolution mask, centroid, and a
    padded+clipped ROI bounding box. Returns (components, geometry) — the
    geometry is exposed so callers can also build the FOV validity mask
    with :func:`compute_fov_validity_mask` using the identical transform.
    """
    labels, n_components = ndimage.label(raw_mask)
    geometry = compute_geometry(raw_image, preprocessing_config)
    processed_labels = resize_label_map(labels, geometry)
    processed_shape = processed_labels.shape

    components: list[LesionComponent] = []
    for original_label in range(1, n_components + 1):
        original_rows, original_cols = np.where(labels == original_label)
        original_area = int(len(original_rows))
        original_centroid = (float(original_rows.mean()), float(original_cols.mean()))
        lesion_id = f"{image_id}_L{original_label:02d}"

        processed_rows, processed_cols = np.where(processed_labels == original_label)
        processed_area = int(len(processed_rows))

        if processed_area == 0:
            components.append(LesionComponent(
                image_id=image_id, lesion_id=lesion_id, original_label=original_label,
                original_area_px=original_area, original_centroid_rc=original_centroid,
                excluded=True, exclusion_reason="vanished_after_resize",
            ))
            continue

        processed_mask = processed_labels == original_label
        processed_centroid = (float(processed_rows.mean()), float(processed_cols.mean()))
        roi_bbox = _pad_and_clip_bbox(processed_rows, processed_cols, roi_padding, processed_shape)

        components.append(LesionComponent(
            image_id=image_id, lesion_id=lesion_id, original_label=original_label,
            original_area_px=original_area, original_centroid_rc=original_centroid,
            excluded=False, exclusion_reason=None,
            processed_area_px=processed_area, processed_centroid_rc=processed_centroid,
            processed_mask=processed_mask, roi_bbox=roi_bbox,
        ))

    return components, geometry


def sample_control_roi(
    roi_shape: tuple[int, int],
    reference_image: np.ndarray,
    forbidden_mask: np.ndarray,
    fov_mask: np.ndarray,
    target_intensity: float,
    rng: np.random.Generator,
    max_attempts: int = 500,
    n_candidates_to_compare: int = 20,
) -> tuple[int, int, int, int] | None:
    """Sample a control ROI of exactly `roi_shape` from `reference_image`
    (the clean x0, so matching is never influenced by any reconstruction),
    fully inside `fov_mask`, not overlapping `forbidden_mask` (the union of
    all lesion masks in the image, so a control never accidentally sits on
    a different lesion), preferring whichever valid candidate's mean
    intensity is closest to `target_intensity` (typically the lesion's own
    local background-ring mean) to keep retinal context comparable.
    Returns (top, bottom, left, right) or None if no valid placement was
    found within `max_attempts` tries.
    """
    height, width = roi_shape
    img_h, img_w = reference_image.shape[:2]
    if height > img_h or width > img_w:
        return None

    valid_candidates: list[tuple[int, int, int, int]] = []
    for _ in range(max_attempts):
        top = int(rng.integers(0, img_h - height + 1))
        left = int(rng.integers(0, img_w - width + 1))
        bottom, right = top + height, left + width

        if not fov_mask[top:bottom, left:right].all():
            continue
        if forbidden_mask[top:bottom, left:right].any():
            continue
        valid_candidates.append((top, bottom, left, right))
        if len(valid_candidates) >= n_candidates_to_compare:
            break

    if not valid_candidates:
        return None

    def _mean_intensity(box: tuple[int, int, int, int]) -> float:
        t, b, l, r = box
        return float(reference_image[t:b, l:r].mean())

    return min(valid_candidates, key=lambda box: abs(target_intensity - _mean_intensity(box)))
