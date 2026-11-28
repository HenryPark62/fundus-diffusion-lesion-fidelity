"""Fig. 1: study design, contrast manipulation and reverse sampling (writes FIGURE_DIR/fig_overview.png).

Panel b uses the saved contrast-edited inputs of IDRiD_59 and their saved noisy inputs at t = 318
(recon_examples.npz in FIGURE_DIR, the same lesion as Fig. 4). Panels a and c are schematic (the small
plot in c is illustrative, gid 'schematic'); panel b shows saved data only. Short labels; formulas and
definitions are in the caption.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import springer_style as sp  # noqa: E402
sys.path.insert(0, str(HERE.parents[1]))
from src.utils.paths import FIGURE_DIR  # noqa: E402

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
OUTFILE = FIGURE_DIR / 'fig_overview.png'
z = np.load(FIGURE_DIR / 'recon_examples.npz')
mask = z['mask'].astype(bool)
fov = z['fov'].astype(bool)
ABAR_318 = 0.3518659174442291  # recon_check.json, abar at t = 318

sp.apply()
INK, GREY = sp.INK, '#555555'
BLUE, GOLD, TEAL = sp.TEXT_BLUE, sp.TEXT_GOLD, sp.TEXT_TEAL  # dark enough for lettering (>= 4.5:1)
W, H = sp.FULL_W, 3.62
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, W), ylim=(0, H)); ax.axis('off'); ax.set_aspect('equal')
FS = sp.FONT


def text(x, y, s, ha='center', va='center', color=INK, bold=False, size=FS, **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, fontweight='bold' if bold else 'normal', **kw)


def box(x, y, w, h, dashed=False, color=INK, lw=0.8, fc='none', round_=True):
    style = 'round,pad=0,rounding_size=0.05' if round_ else 'square,pad=0'
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fill=fc != 'none', facecolor=fc, edgecolor=color, lw=lw,
                                linestyle='--' if dashed else '-'))


def arrow(a, b, color=INK, lw=0.9, ls='-'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', lw=lw, color=color, mutation_scale=8, linestyle=ls,
                                 shrinkA=0, shrinkB=0))


def stack(x, y, w, h, n=3, off=0.05, fc='white'):
    for k in reversed(range(n)):
        ax.add_patch(Rectangle((x + k * off, y + k * off), w, h, facecolor=fc, edgecolor=INK, lw=0.7, zorder=3 + (n - k)))


def letter(x, y, s):
    fig.text(x / W, y / H, s, fontsize=sp.LABEL, fontweight='bold', ha='left', va='top')


def disp(x):
    return np.clip((x + 1) / 2, 0, 1)


# ---------------- a: study design (schematic) ----------------
letter(0.02, H - 0.02, 'a')
y0, bh = 2.08, 1.28
yc = y0 + bh / 2
# training data
box(0.05, y0, 1.16, bh, color=GREY)
text(0.63, y0 + 1.10, 'APTOS 2019', bold=True)
stack(0.40, y0 + 0.50, 0.36, 0.30, fc='#f3f3f3')
text(0.63, y0 + 0.31, '3087 train', color=BLUE)
text(0.63, y0 + 0.13, '423 val', color=GOLD)
arrow((1.24, yc), (1.42, yc))
# denoiser: a small U icon only; the real architecture is drawn in the architecture figure
box(1.45, y0, 2.27, bh, dashed=True, color=GREY)
text(2.585, y0 + 1.10, 'U-Net', bold=True)
sw_, gp_ = 0.10, 0.06
levels = [(y0 + 0.74, 0.40), (y0 + 0.56, 0.28), (y0 + 0.40, 0.18)]  # (centre, height), schematic
for k, (yy, hh) in enumerate(levels):
    xe = 1.95 + k * (sw_ + gp_); xd = 3.12 - k * (sw_ + gp_)
    ax.add_patch(Rectangle((xe, yy - hh / 2), sw_, hh, facecolor=matplotlib.colors.to_rgba(sp.BLUE, .22), edgecolor=INK, lw=0.6))
    ax.add_patch(Rectangle((xd, yy - hh / 2), sw_, hh, facecolor=matplotlib.colors.to_rgba(sp.GREEN, .22), edgecolor=INK, lw=0.6))
    arrow((xe + sw_ + 0.03, yy), (xd - 0.03, yy), color=GREY, lw=0.7, ls='--')
text(2.585, y0 + 0.16, 'A32, A64')
arrow((3.75, yc), (3.93, yc))
# main evaluation
box(3.96, y0, 1.30, bh, color=GREY)
text(4.61, y0 + 1.10, 'Main: A64', bold=True)
text(4.61, y0 + 0.80, 'IDRiD', color=BLUE)
text(4.61, y0 + 0.55, '40 images')
text(4.61, y0 + 0.31, '150 lesions')
arrow((5.29, yc), (5.47, yc))
# further experiments
box(5.50, y0, 1.32, bh, dashed=True, color=GREY)
text(6.16, y0 + 1.10, 'Further', bold=True)
for k, s in enumerate(('A32 model', 'DDR data', 'LED model', 'Grader')):
    text(6.16, y0 + 0.84 - k * 0.22, s, color=TEAL if k == 1 else INK)

# ---------------- b: contrast manipulation (saved data) ----------------
letter(0.02, 1.98, 'b')
full = disp(z['ref_lam1']).copy(); full[~fov] = 0
fx, fy, fs = 0.10, 0.62, 1.04
ax.imshow(full, extent=(fx, fx + fs, fy, fy + fs), interpolation='lanczos')
rr, cc = np.where(mask)
HALF = 40
BAR_PX = 20  # scale bar length in processed-image pixels, as in the reconstruction-example figure
r0 = int(round((rr.min() + rr.max()) / 2 - HALF)); c0 = int(round((cc.min() + cc.max()) / 2 - HALF))
r0 = min(max(r0, 0), 512 - 2 * HALF); c0 = min(max(c0, 0), 512 - 2 * HALF)
bxx = fx + fs * c0 / 512; byy = fy + fs * (1 - (r0 + 2 * HALF) / 512); bss = fs * 2 * HALF / 512
ax.add_patch(Rectangle((bxx, byy), bss, bss, fill=False, edgecolor=sp.BLUE, lw=1.0))
text(fx + fs / 2, fy - 0.10, 'Original')
cs, cg, cx0 = 0.62, 0.07, 1.36
cy_clean, cy_noisy = 1.10, 0.16
arrow((bxx + bss, byy + bss / 2), (cx0 - 0.03, cy_clean + cs / 2), sp.BLUE, lw=0.8)
eps = []
for k, (lam, col) in enumerate(zip(('0.5', '1', '1.5'), (BLUE, GOLD, TEAL))):
    x = cx0 + k * (cs + cg)
    crop = disp(z['ref_lam' + lam][r0:r0 + 2 * HALF, c0:c0 + 2 * HALF])
    ax.imshow(crop, extent=(x, x + cs, cy_clean, cy_clean + cs), interpolation='nearest')
    ax.contour(np.flipud(mask[r0:r0 + 2 * HALF, c0:c0 + 2 * HALF].astype(float)), levels=[.5],
               extent=(x, x + cs, cy_clean, cy_clean + cs), colors=[INK], linewidths=.6)
    ax.add_patch(Rectangle((x, cy_clean), cs, cs, fill=False, edgecolor=col, lw=1.0))
    text(x + cs / 2, cy_clean + cs + 0.10, r'$\lambda$ = ' + lam, color=col)
    xt = z['xt_t318_lam' + lam]
    noisy = disp(np.clip(xt / np.sqrt(ABAR_318), -1, 1)[r0:r0 + 2 * HALF, c0:c0 + 2 * HALF])
    ax.imshow(noisy, extent=(x, x + cs, cy_noisy, cy_noisy + cs), interpolation='nearest')
    ax.add_patch(Rectangle((x, cy_noisy), cs, cs, fill=False, edgecolor=col, lw=1.0))
    arrow((x + cs / 2, cy_clean - 0.02), (x + cs / 2, cy_noisy + cs + 0.02), INK, lw=0.8)
    if k == 0:  # scale bar on the first noisy crop (same scale as the clean crops above, no lesion to cover):
        # 20 pixels of the 512 x 512 processed image; the crop is 2 * HALF pixels wide
        bl = cs * BAR_PX / (2 * HALF)
        ax.plot([x + 0.04, x + 0.04 + bl], [cy_noisy + 0.05, cy_noisy + 0.05], color='white', lw=1.6,
                solid_capstyle='butt', gid='scalebar', zorder=6,
                path_effects=[patheffects.withStroke(linewidth=3.6, foreground='black')])  # dark edge on the noise
        ax.text(x + 0.04, cy_noisy + 0.08, f'{BAR_PX} px', color='white', fontsize=FS, ha='left', va='bottom', zorder=6,
                bbox=dict(boxstyle='round,pad=0.12', fc='black', ec='none', alpha=.75))
    eps.append((xt - np.sqrt(ABAR_318) * z['ref_lam' + lam]) / np.sqrt(1 - ABAR_318))
text(cx0 + cs + cg / 2 + 0.02, (cy_clean + cy_noisy + cs) / 2, r'+ $\epsilon$', ha='left')
text(cx0 - 0.06, cy_noisy + cs / 2, 'Noisy', ha='right')

# ---------------- c: reverse sampling and response measures (schematic) ----------------
letter(3.58, 1.98, 'c')
xr = cx0 + 3 * cs + 2 * cg
arrow((xr + 0.03, cy_noisy + cs / 2), (3.62, cy_noisy + cs / 2))
box(3.65, 0.25, 0.84, 0.44)
text(4.07, 0.47, 'DDPM or\nDDIM ($\\eta$)', linespacing=1.2)
arrow((4.52, 0.47), (4.70, 0.47))
stack(4.73, 0.27, 0.62, 0.30)
text(4.73 + 0.31, 0.27 + 0.15, 'Outputs', zorder=10)
text(4.73 + 0.41, 0.12, 'seeds 1 … $M$')
# small illustrative plot: output contrast against input contrast, one line per seed
pa = fig.add_axes([4.05 / W, 1.05 / H, 1.95 / W, 0.70 / H])
cx = np.array([1.0, 2.0, 3.0])
for slope, b0, mk in ((0.42, 0.20, 'o'), (0.60, 0.05, 's'), (0.78, -0.08, '^')):
    pa.plot(cx, b0 + slope * cx, '-', marker=mk, ms=3, color=GREY, lw=0.9, gid='schematic')
pa.set_xlim(0.6, 3.75); pa.set_ylim(0, 2.6)
pa.set_xticks([]); pa.set_yticks([])
for s_ in ('top', 'right'):
    pa.spines[s_].set_visible(False)
pa.set_xlabel('Input contrast', labelpad=2, loc='left'); pa.set_ylabel('Output', labelpad=2)
pa.annotate('', xy=(3.22, 0.20 + 0.42 * 3), xytext=(3.22, -0.08 + 0.78 * 3),
            arrowprops=dict(arrowstyle='<->', lw=0.8, color=INK, shrinkA=0, shrinkB=0))
pa.text(3.30, 1.75, 'spread', ha='left', va='center', fontsize=FS)
pa.text(1.6, 1.6, 'slope', ha='center', va='bottom', fontsize=FS)
arrow((5.25, 0.60), (5.25, 0.98))

fig.savefig(OUTFILE, dpi=600)
e = np.stack(eps)
print('wrote', OUTFILE, 'crop', r0, c0, 'same forward noise across lambda: max |eps_k - eps_1| =',
      float(np.abs(e - e[1]).max()))
