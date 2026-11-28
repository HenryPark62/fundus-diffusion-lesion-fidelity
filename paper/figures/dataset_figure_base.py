"""Example list and loaders for the IDRiD dataset figure (used by plot_dataset.py).

Real IDRiD fundus images with their pixel-level lesion masks (MA/HE/EX/SE), one example per lesion
type: a large zoomed ROI on top, connected to a small box on the full image below. Running this file
directly writes an earlier draft of the figure to FIGURE_DIR/figure_dataset_idrid.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle
from PIL import Image
from scipy import ndimage

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.paths import FIGURE_DIR, IDRID_SEG_DIR  # noqa: E402

IDRID_ROOT = IDRID_SEG_DIR
FIG_DIR = FIGURE_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

# (lesion code, split folder, image id, mask folder name, outline color)
# Colors are deliberately dark/saturated so the ROI box and contour read clearly
# against the fundus image. SE gets no special visual treatment here -- that this
# project studies SE specifically is stated in the figure caption, not the image.
EXAMPLES = [
    ("MA", "a. Training Set", "IDRiD_39", "1. Microaneurysms", "#1B7A1B"),
    ("HE", "a. Training Set", "IDRiD_17", "2. Haemorrhages", "#A31E1E"),
    ("EX", "a. Training Set", "IDRiD_10", "3. Hard Exudates", "#8F6508"),
    ("SE", "b. Testing Set", "IDRiD_59", "4. Soft Exudates", "#00507D"),
]

LESION_NAME = {
    "MA": "Microaneurysm",
    "HE": "Haemorrhage",
    "EX": "Hard Exudate",
    "SE": "Soft Exudate",
}


def _load_image(split: str, image_id: str) -> np.ndarray:
    p = IDRID_ROOT / "1. Original Images" / split / f"{image_id}.jpg"
    return np.array(Image.open(p).convert("RGB"))


def _load_mask(split: str, image_id: str, folder: str, code: str) -> np.ndarray:
    p = IDRID_ROOT / "2. All Segmentation Groundtruths" / split / folder / f"{image_id}_{code}.tif"
    return np.array(Image.open(p).convert("L")) > 0


CROP_SIDE = 420  # fixed zoom-window size (px, at native image resolution) -- identical for every panel


def _best_component_center(mask: np.ndarray, erosion_iter: int = 3, max_extent: int = 340,
                            border_margin: int = 50) -> tuple[float, float]:
    """Centroid of a genuinely LOCAL lesion instance, not the bounding box of
    every instance combined. For diffuse/scattered lesion types (HE, EX),
    the single largest raw connected component can span nearly the whole
    retina (touching specks merge into one blob), which defeats the point of
    a 'zoomed-in' inset. Eroding first breaks weak bridges between adjacent
    lesions; among the resulting components, we prefer the largest one whose
    extent fits inside the zoom window (falling back to the largest overall
    if none do), and skip components touching the image border."""
    eroded = ndimage.binary_erosion(mask, iterations=erosion_iter)
    labeled, n = ndimage.label(eroded)
    H, W = mask.shape
    candidates = []
    for lbl in range(1, n + 1):
        ys, xs = np.where(labeled == lbl)
        if len(ys) < 20:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        if y0 < border_margin or x0 < border_margin or y1 > H - border_margin or x1 > W - border_margin:
            continue
        candidates.append((len(ys), ys.mean(), xs.mean(), max(y1 - y0, x1 - x0)))
    if not candidates:
        ys, xs = np.where(mask)
        return ys.mean(), xs.mean()
    good = [c for c in candidates if c[3] <= max_extent]
    pool = good if good else candidates
    _, cy, cx, _ = max(pool, key=lambda c: c[0])
    return cy, cx


def _fixed_bbox(mask: np.ndarray, side: int = CROP_SIDE) -> tuple[int, int, int, int]:
    cy, cx = _best_component_center(mask)
    H, W = mask.shape
    y0n = max(0, int(cy - side / 2))
    y1n = min(H, int(cy + side / 2))
    x0n = max(0, int(cx - side / 2))
    x1n = min(W, int(cx + side / 2))
    return y0n, y1n, x0n, x1n


def figure_dataset_overview():
    n = len(EXAMPLES)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 7.4),
                              gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.16, "wspace": 0.08})
    fig.subplots_adjust(top=0.98, bottom=0.10, left=0.02, right=0.98)

    for col, (code, split, image_id, folder, color) in enumerate(EXAMPLES):
        img = _load_image(split, image_id)
        mask = _load_mask(split, image_id, folder, code)
        y0, y1, x0, x1 = _fixed_bbox(mask)

        # --- top: large zoomed ROI, Fast-DDPM style ---
        ax_zoom = axes[0, col]
        crop = img[y0:y1, x0:x1]
        crop_mask = mask[y0:y1, x0:x1]
        ax_zoom.imshow(crop)
        ax_zoom.contour(crop_mask, levels=[0.5], colors=[color], linewidths=2.6)
        ax_zoom.set_xticks([]); ax_zoom.set_yticks([])
        for spine in ax_zoom.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3.2)

        # --- bottom: full fundus image with a small ROI box ---
        ax_full = axes[1, col]
        ax_full.imshow(img)
        box_h, box_w = y1 - y0, x1 - x0
        rect = Rectangle((x0, y0), box_w, box_h, fill=False, edgecolor=color, linewidth=2.4)
        ax_full.add_patch(rect)
        ax_full.set_xticks([]); ax_full.set_yticks([])
        for spine in ax_full.spines.values():
            spine.set_visible(False)

        # --- diagonal arrow: ROI box (bottom) -> zoomed inset (top) ---
        # NOTE: xyB deliberately uses axes-fraction (not data) coordinates. A data-coordinate
        # target on an axes holding a small imshow raster silently drops the ConnectionPatch
        # under matplotlib's Agg renderer (reproduced in isolation); axes-fraction sidesteps it.
        arrow = ConnectionPatch(
            xyA=((x0 + x1) / 2, y0), coordsA="data", axesA=ax_full,
            xyB=(0.5, 0.0), coordsB="axes fraction", axesB=ax_zoom,
            color=color, linewidth=2.4, arrowstyle="-|>", mutation_scale=22, zorder=10,
        )
        fig.add_artist(arrow)

        letter = chr(ord("a") + col)
        label = f"({letter}) {LESION_NAME[code]} ({code})"
        ax_full.set_xlabel(label, fontsize=14.5, color="#1a1a1a", weight="normal", labelpad=10)

    fig.savefig(FIG_DIR / "figure_dataset_idrid.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("figure_dataset_idrid.png saved")


if __name__ == "__main__":
    figure_dataset_overview()
