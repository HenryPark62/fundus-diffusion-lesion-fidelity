"""Fig. 3: one IDRiD example per annotated lesion class (writes FIGURE_DIR/fig_dataset.png).

Uses the example list and loaders of dataset_figure_base.py. Images and masks are read unchanged from
the public IDRiD segmentation release (IDRID_SEG_DIR). Drawn at the Springer full width (174 mm) with
Arial 8 pt lettering, lowercase panel letters and 100-pixel scale bars on the magnified views.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import springer_style as sp  # noqa: E402
sys.path.insert(0, str(HERE.parents[1]))
from src.utils.paths import FIGURE_DIR  # noqa: E402

spec = importlib.util.spec_from_file_location("dataset_fig", HERE / "dataset_figure_base.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

OUTFILE = FIGURE_DIR / "fig_dataset.png"
NAMES = {"MA": "Microaneurysm", "HE": "Hemorrhage", "EX": "Hard exudate", "SE": "Soft exudate"}
BAR_PX = 100  # scale bar length in original-image pixels


def main():
    n = len(base.EXAMPLES)
    sp.apply()
    W = sp.FULL_W
    margin, colgap = 0.03, 0.08
    cw = (W - 2 * margin - (n - 1) * colgap) / n
    top, mid, bottom = 0.20, 0.30, 0.24
    full_h = None
    imgs = []
    for code, split, image_id, folder, color in base.EXAMPLES:
        img = base._load_image(split, image_id)
        imgs.append((img, base._load_mask(split, image_id, folder, code)))
    full_h = cw * imgs[0][0].shape[0] / imgs[0][0].shape[1]
    H = top + cw + mid + full_h + bottom
    fig = plt.figure(figsize=(W, H))

    def ax_at(x, y_top, w, h):
        return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])

    for col, ((code, split, image_id, folder, color), (img, mask)) in enumerate(zip(base.EXAMPLES, imgs)):
        x = margin + col * (cw + colgap)
        y0, y1, x0, x1 = base._fixed_bbox(mask)
        ax_zoom = ax_at(x, top, cw, cw)
        ax_zoom.imshow(img[y0:y1, x0:x1])
        ax_zoom.contour(mask[y0:y1, x0:x1], levels=[0.5], colors=[color], linewidths=1.2)
        ax_zoom.set_xticks([]); ax_zoom.set_yticks([])
        for spine in ax_zoom.spines.values():
            spine.set_edgecolor(color); spine.set_linewidth(1.5)
        h_, w_ = y1 - y0, x1 - x0  # scale bar, bottom right of the magnified view
        ax_zoom.plot([w_ - 18 - BAR_PX, w_ - 18], [h_ - 24, h_ - 24], color="white", lw=1.6,
                     solid_capstyle="butt", gid="scalebar")
        ax_zoom.text(w_ - 18 - BAR_PX / 2, h_ - 34, f"{BAR_PX} px", color="white", fontsize=sp.FONT, ha="center", va="bottom",
                     bbox=dict(boxstyle="round,pad=0.12", fc="black", ec="none", alpha=.75))
        ax_full = ax_at(x, top + cw + mid, cw, full_h)
        ax_full.imshow(img)
        ax_full.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linewidth=1.2))
        ax_full.set_xticks([]); ax_full.set_yticks([])
        for spine in ax_full.spines.values():
            spine.set_visible(False)
        fig.add_artist(ConnectionPatch(xyA=((x0 + x1) / 2, y0), coordsA="data", axesA=ax_full,
                                       xyB=(0.5, 0.0), coordsB="axes fraction", axesB=ax_zoom,
                                       color=color, linewidth=1.2, arrowstyle="-|>", mutation_scale=10, zorder=10))
        fig.text(x / W, 1 - 0.02 / H, chr(ord("a") + col), fontsize=sp.LABEL, fontweight="bold", ha="left", va="top")
        fig.text((x + cw / 2) / W, 1 - (top + cw + mid + full_h + 0.06) / H, NAMES[code], fontsize=sp.FONT,
                 ha="center", va="top", color=sp.INK)
    fig.savefig(OUTFILE, dpi=600)
    plt.close(fig)
    print("wrote", OUTFILE, [e[2] for e in base.EXAMPLES])


if __name__ == "__main__":
    main()
