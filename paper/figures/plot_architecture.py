"""Fig. 2: forward corruption, the A64 U-Net and reverse sampling (writes FIGURE_DIR/fig_architecture.png).

Architecture facts are taken from the code and the A64 checkpoint used in the paper:
src/diffusion/unet.py with the configuration stored in the checkpoint (update 71,000): image_size 512,
base_channels 64 (A32: 32), channel multipliers (1, 2, 4), two residual blocks per encoder level and three
per decoder level, single-head self-attention at 128 x 128 (encoder, middle, decoder), GroupNorm(32) and
SiLU, stride-2 3x3 convolution down, nearest x2 + 3x3 convolution up, concatenated skips, sinusoidal time
embedding (128) -> Linear -> SiLU -> Linear (4C) added in every residual block, output GroupNorm -> SiLU ->
3x3 convolution predicting the noise. Parameters: A64 15,741,315, A32 3,952,835.
Samplers: src/diffusion/ddpm.py and ddim.py; schedule: linear beta 1e-4..0.02, T = 1000.

Panels a and c use only saved data of IDRiD_59 (recon_examples.npz and recon_check.json in FIGURE_DIR,
written by recon_examples.py: clean input, noisy inputs at t = 77 and 318, and the A64 reconstructions at
t = 318); the network drawing in b and the sampling diagram in c are schematic.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import Circle, ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import springer_style as sp  # noqa: E402
sys.path.insert(0, str(HERE.parents[1]))
from src.utils.paths import FIGURE_DIR  # noqa: E402

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
OUTFILE = FIGURE_DIR / 'fig_architecture.png'
z = dict(np.load(FIGURE_DIR / 'recon_examples.npz'))
check = json.loads((FIGURE_DIR / 'recon_check.json').read_text(encoding='utf-8'))
assert check['max_abs_roi_pixel_diff'] == 0 and check['max_abs_output_contrast_diff'] == 0
assert check['parameters'] == 15741315
if not check['checkpoint_sha256'].startswith('76aa8e3c'):  # published A64 checkpoint
    print('note: examples come from a different A64 checkpoint than the published one')
abar = {int(k): v for k, v in check['abar'].items()}

sp.apply()
plt.rcParams.update({'mathtext.default': 'it'})
INK, GREY = sp.INK, '#555555'
W, H = sp.FULL_W, 3.62
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, W), ylim=(0, H)); ax.axis('off'); ax.set_aspect('equal')
FS = sp.FONT
YEL = '#FFD400'

mask = z['mask'].astype(bool); fov = z['fov'].astype(bool)
rr, cc = np.where(mask)
HALF = 48  # same 96-pixel crop as the reconstruction-example figure
cy, cx = (rr.min() + rr.max() + 1) / 2, (cc.min() + cc.max() + 1) / 2
r0 = min(max(int(round(cy - HALF)), 0), 512 - 2 * HALF); c0 = min(max(int(round(cx - HALF)), 0), 512 - 2 * HALF)
CR = (slice(r0, r0 + 2 * HALF), slice(c0, c0 + 2 * HALF))
BAR_PX = 20


def text(x, y, s, ha='center', va='center', color=INK, bold=False, **kw):
    return ax.text(x, y, s, fontsize=FS, ha=ha, va=va, color=color, fontweight='bold' if bold else 'normal', **kw)


def arrow(a, b, color=INK, lw=0.9, ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', lw=lw, color=color, mutation_scale=8, linestyle=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}'))


def disp(x):
    return np.clip((x + 1) / 2, 0, 1)


def crop(x0, y0, s, img, label=None, bar=False):
    """Real-data thumbnail of the 96-pixel lesion crop, with the lesion outline dashed."""
    ax.imshow(disp(img[CR]), extent=(x0, x0 + s, y0, y0 + s), interpolation='nearest')
    ax.contour(np.flipud(mask[CR].astype(float)), levels=[.5], extent=(x0, x0 + s, y0, y0 + s), colors=[YEL],
               linewidths=.7, linestyles='--')
    ax.add_patch(Rectangle((x0, y0), s, s, fill=False, edgecolor='#777777', lw=sp.MIN_LW))
    if label:
        ax.text(x0 + 0.03, y0 + s - 0.03, label, fontsize=FS, color='white', ha='left', va='top',
                bbox=dict(boxstyle='round,pad=0.12', fc='black', ec='none', alpha=.75))
    if bar:  # bottom right, in the black corner outside the field of view
        bl = s * BAR_PX / (2 * HALF)
        ax.plot([x0 + s - 0.04 - bl, x0 + s - 0.04], [y0 + 0.05, y0 + 0.05], color='white', lw=1.6,
                solid_capstyle='butt', gid='scalebar', path_effects=[patheffects.withStroke(linewidth=3.6, foreground='black')])
        ax.text(x0 + s - 0.04 - bl / 2, y0 + 0.08, f'{BAR_PX} px', fontsize=FS, color='white', ha='center', va='bottom',
                bbox=dict(boxstyle='round,pad=0.12', fc='black', ec='none', alpha=.75))


def slab(x, yc, w, h, fc, hatch=False):
    ax.add_patch(Rectangle((x, yc - h / 2), w, h, facecolor=fc, edgecolor=INK, lw=0.6,
                           hatch='////' if hatch else None))


# ---------------- a: forward corruption (saved data) ----------------
fig.text(0.02 / W, 1 - 0.02 / H, 'a', fontsize=sp.LABEL, fontweight='bold', ha='left', va='top')
full = disp(z['ref_lam1']).copy(); full[~fov] = 0
fx, fy, fs = 0.06, 2.80, 0.70
ax.imshow(full, extent=(fx, fx + fs, fy, fy + fs), interpolation='lanczos')
bx0 = fx + fs * c0 / 512; by0 = fy + fs * (1 - (r0 + 2 * HALF) / 512); bs = fs * 2 * HALF / 512
ax.add_patch(Rectangle((bx0, by0), bs, bs, fill=False, edgecolor=YEL, lw=0.9))
cs = 0.66
xa = 0.98
crop(xa, 2.80, cs, z['ref_lam1'], 'Clean', bar=True)
for (px, py), (qx, qy) in (((bx0 + bs, by0 + bs), (xa, 2.80 + cs)), ((bx0 + bs, by0), (xa, 2.80))):
    ax.plot([px, qx], [py, qy], color=GREY, lw=0.6, ls=':')
oc = (xa + cs / 2, 2.55)
ax.add_patch(Circle(oc, 0.085, facecolor='white', edgecolor=INK, lw=0.8, zorder=4))
text(oc[0], oc[1] - 0.005, '+', zorder=5)
arrow((oc[0], 2.79), (oc[0], oc[1] + 0.09))
text(oc[0] - 0.33, oc[1], r'$\epsilon$')
arrow((oc[0] - 0.27, oc[1]), (oc[0] - 0.09, oc[1]))
ys = [(1.72, 77), (0.98, 318)]
xb = xa - 0.10  # bracket from the operator to both noise levels
ax.plot([oc[0] - 0.06, xb, xb], [oc[1] - 0.06, oc[1] - 0.06 - 0.0, ys[-1][0] + cs / 2], color=INK, lw=0.8)
for y0, t in ys:
    noisy = np.clip(z[f'xt_t{t}_lam1'] / np.sqrt(abar[t]), -1, 1)
    crop(xa, y0, cs, noisy, f'$t$ = {t}')
    arrow((xb, y0 + cs / 2), (xa - 0.01, y0 + cs / 2))

# ---------------- b: U-Net noise predictor (schematic, A64 widths) ----------------
fig.text(1.82 / W, 1 - 0.02 / H, 'b', fontsize=sp.LABEL, fontweight='bold', ha='left', va='top')
ENC, DEC, MID = matplotlib.colors.to_rgba(sp.BLUE, .22), matplotlib.colors.to_rgba(sp.GREEN, .22), '#e6e6e6'
L = {1: (2.55, 0.50, 0.07), 2: (1.90, 0.36, 0.10), 3: (1.32, 0.26, 0.14)}  # level: (centre y, height, width)
gap = 0.035
enc_x = {1: 2.10, 2: 2.19, 3: 2.28}
dec_x = {3: 3.93, 2: 4.13, 1: 4.33}
arrow((oc[0] + 0.09, oc[1]), (1.98, 2.55))
slab(2.00, 2.55, 0.035, 0.50, '#bbbbbb')  # 3x3 input convolution
enc_end, dec_start = {}, {}
for lv in (1, 2, 3):
    y, h, w = L[lv]
    for k in range(2):
        slab(enc_x[lv] + k * (w + gap), y, w, h, ENC, hatch=lv == 3)
    enc_end[lv] = enc_x[lv] + 2 * w + gap
    for k in range(3):
        slab(dec_x[lv] + k * (w + gap), y, w, h, DEC, hatch=lv == 3)
    dec_start[lv] = dec_x[lv]
# downsampling and upsampling arrows
arrow((enc_x[1] + 0.07, L[1][0] - L[1][1] / 2 - 0.01), (enc_x[1] + 0.07, L[2][0] + L[2][1] / 2 + 0.01))
arrow((enc_x[2] + 0.10, L[2][0] - L[2][1] / 2 - 0.01), (enc_x[2] + 0.10, L[3][0] + L[3][1] / 2 + 0.01))
arrow((dec_x[3] + 0.38, L[3][0] + L[3][1] / 2 + 0.01), (dec_x[3] + 0.38, L[2][0] - L[2][1] / 2 - 0.01))
arrow((dec_x[2] + 0.30, L[2][0] + L[2][1] / 2 + 0.01), (dec_x[2] + 0.30, L[1][0] - L[1][1] / 2 - 0.01))
# skip connections (concatenation) and level labels
for lv, lab in ((1, '512², 64'), (2, '256², 128'), (3, '128², 256')):
    y = L[lv][0]
    arrow((enc_end[lv] + 0.03, y), (dec_start[lv] - 0.03, y), color=GREY, lw=0.7, ls='--')
    text((enc_end[lv] + dec_start[lv]) / 2, y + 0.11, lab)
# middle block: residual, attention, residual at 128 x 128
ym, hm = 0.86, 0.26
mx = 2.86
slab(mx, ym, 0.14, hm, MID); slab(mx + 0.175, ym, 0.14, hm, 'white', hatch=True); slab(mx + 0.35, ym, 0.14, hm, MID)
text(mx + 0.245, ym - 0.22, 'Middle')
arrow((enc_x[3] + 0.16, L[3][0] - L[3][1] / 2 - 0.01), (mx - 0.02, ym + 0.02), rad=0.25)
arrow((mx + 0.51, ym + 0.02), (dec_x[3] + 0.20, L[3][0] - L[3][1] / 2 - 0.01), rad=0.25)
# output convolution and predicted noise
xo = dec_x[1] + 3 * 0.07 + 2 * gap + 0.035
slab(xo, 2.55, 0.035, 0.50, '#bbbbbb')
text(enc_x[1] + 0.05, 3.03, 'Encoder', bold=True)
text(dec_x[1] + 0.14, 3.03, 'Decoder', bold=True)
# time embedding, added in every residual block (schematic: two feeds drawn)
tb = FancyBboxPatch((3.02, 3.18), 0.62, 0.22, boxstyle='round,pad=0,rounding_size=0.04', facecolor='#f3f3f3',
                    edgecolor=INK, lw=0.7)
ax.add_patch(tb)
text(3.33, 3.29, 'Time emb.')
arrow((3.02, 3.29), (enc_x[1] + 0.12, L[1][0] + L[1][1] / 2 + 0.01), color=GREY, lw=0.7, rad=0.15)
arrow((3.64, 3.29), (dec_x[1] + 0.12, L[1][0] + L[1][1] / 2 + 0.01), color=GREY, lw=0.7, rad=-0.15)
text(3.33, 3.52, '$t$')
arrow((3.33, 3.46), (3.33, 3.41), lw=0.7)

# ---------------- c: reverse sampling (schematic, saved outputs) ----------------
fig.text(5.13 / W, 1 - 0.02 / H, 'c', fontsize=sp.LABEL, fontweight='bold', ha='left', va='top')
arrow((xo + 0.04, 2.55), (5.22, 2.55))
text(xo + 0.22, 2.68, r'$\hat{\epsilon}$')
rb = FancyBboxPatch((5.25, 2.38), 0.80, 0.34, boxstyle='round,pad=0,rounding_size=0.05', facecolor='#f3f3f3',
                    edgecolor=INK, lw=0.8)
ax.add_patch(rb)
text(5.65, 2.55, 'Reverse step')
ax.add_patch(FancyArrowPatch((5.92, 2.73), (5.38, 2.73), arrowstyle='-|>', lw=0.8, color=INK, mutation_scale=8,
                             connectionstyle='arc3,rad=0.9', shrinkA=0, shrinkB=0))
text(5.65, 3.08, '≤ 100 steps')
sw = (6.42, 2.55)
arrow((6.06, 2.55), (sw[0] - 0.09, sw[1]))
ax.add_patch(Circle(sw, 0.09, facecolor='white', edgecolor=INK, lw=0.8, zorder=4))
text(sw[0], sw[1], r'$\eta$', zorder=5)
x_det, x_sto = 5.20, 6.10
arrow((sw[0] - 0.06, sw[1] - 0.07), (x_det + cs / 2, 2.30), rad=-0.2)
arrow((sw[0], sw[1] - 0.09), (x_sto + cs / 2, 2.30))
text(x_det + cs / 2, 2.20, r'DDIM ($\eta$ = 0)')
text(x_sto + cs / 2, 2.20, r'DDPM ($\eta$ = 1)')
crop(x_det, 1.46, cs, z['pred_ddim_eta0_t318_lam1_rs20000000'])
crop(x_sto, 1.46, cs, z['pred_ddpm_etaNone_t318_lam1_rs20000000'], 'seed 1')
crop(x_sto, 0.72, cs, z['pred_ddpm_etaNone_t318_lam1_rs20000001'], 'seed 2')
text(x_det + cs / 2, 1.36, 'Deterministic')
text(x_sto + cs / 2, 0.62, 'Stochastic')

# ---------------- one-line legend ----------------
ly = 0.22
items = [('slab', MID, False, 'Res block'), ('slab', 'white', True, 'Attention'), ('conv', '#bbbbbb', False, 'Conv'),
         ('skip', None, None, 'Skip (concat)'), ('down', None, None, 'Stride-2 conv'), ('up', None, None, 'Upsample + conv')]
lx = 1.30
for kind, fc, hatch, lab in items:
    if kind in ('slab', 'conv'):
        ax.add_patch(Rectangle((lx, ly - 0.09), 0.07 if kind == 'slab' else 0.035, 0.18, facecolor=fc, edgecolor=INK,
                               lw=0.6, hatch='////' if hatch else None))
        tx = lx + (0.12 if kind == 'slab' else 0.085)
    elif kind == 'skip':
        arrow((lx, ly), (lx + 0.26, ly), color=GREY, lw=0.7, ls='--'); tx = lx + 0.31
    elif kind == 'down':
        arrow((lx + 0.04, ly + 0.09), (lx + 0.04, ly - 0.09)); tx = lx + 0.12
    else:
        arrow((lx + 0.04, ly - 0.09), (lx + 0.04, ly + 0.09)); tx = lx + 0.12
    t_ = text(tx, ly, lab, ha='left')
    fig.canvas.draw()
    bb = t_.get_window_extent(fig.canvas.get_renderer())
    lx = tx + bb.width / fig.dpi + 0.22

fig.savefig(OUTFILE, dpi=600)
print('wrote', OUTFILE, 'crop', r0, c0, 2 * HALF, 'legend ends at', round(lx, 2), 'in')
