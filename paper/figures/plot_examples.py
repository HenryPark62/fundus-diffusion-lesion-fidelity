"""Fig. 4: A64 reconstructions of one soft exudate (writes FIGURE_DIR/fig_examples.png).

Reads recon_examples.npz and recon_check.json from FIGURE_DIR (made by recon_examples.py). Drawn at the
Springer full width (174 mm) with Arial 8 pt lettering, lowercase panel letters and 20-pixel scale bars.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src.metrics.robust_contrast import local_ring
import springer_style as sp  # noqa: E402
from src.utils.paths import FIGURE_DIR  # noqa: E402

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
OUTFILE = FIGURE_DIR / 'fig_examples.png'
z = dict(np.load(FIGURE_DIR / 'recon_examples.npz'))
check = json.loads((FIGURE_DIR / 'recon_check.json').read_text(encoding='utf-8'))
REPRODUCED = check['max_abs_roi_pixel_diff'] <= 1e-3 and check['max_abs_output_contrast_diff'] <= 1e-3

mask = z['mask'].astype(bool); fov = z['fov'].astype(bool)
ring = local_ring(mask, 6)
rr, cc = np.where(mask)
cy, cx = (rr.min() + rr.max() + 1) / 2, (cc.min() + cc.max() + 1) / 2
HALF = 48
r0 = int(round(cy - HALF)); c0 = int(round(cx - HALF))
r0 = min(max(r0, 0), 512 - 2 * HALF); c0 = min(max(c0, 0), 512 - 2 * HALF)
CR = (slice(r0, r0 + 2 * HALF), slice(c0, c0 + 2 * HALF))
abar = {int(k): v for k, v in check['abar'].items()}
SD = {int(k): v for k, v in check['noise_sd'].items()}
TIMES = [77, 318, 700]
BAR_PX = 20  # scale bar length in processed-image pixels


def disp(x):  # [-1,1] -> [0,1]
    return np.clip((x + 1) / 2, 0, 1)


def contrast(x):
    return float(np.median(x[mask]) - np.median(x[ring]))


def sdfmt(v): return f'{v:.2f}' if v < 10 else f'{v:.1f}'


sp.apply()
plt.rcParams.update({'mathtext.default': 'it'})
INK = sp.INK
W = sp.FULL_W  # 174 mm
s = 1.28       # crop size in panel b, inches
gap = 0.06
left_w = 1.62
lab_w = 0.86   # row-label column
sep = 0.33     # extra space between panel a and panel b
top_h = 0.44
lam_s = 1.03   # crop size in panel c
lam_gap = 0.05
grp_gap = 0.22
H = top_h + 4 * s + 3 * gap + 0.62 + lam_s + 0.05
fig = plt.figure(figsize=(W, H))


def ax_at(x, y_top, w, h):
    """x, y_top in inches from left/top."""
    return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])


def label(x, y_top, txt, ha='center', va='bottom', **kw):
    """Text placed in inches from the left/top edges."""
    return fig.text(x / W, 1 - y_top / H, txt, ha=ha, va=va, fontsize=sp.FONT, color=INK, **kw)


def show_crop(ax, img, outline=True, value=None, bar=False):
    ax.imshow(disp(img[CR]), interpolation='nearest')
    if outline:
        ax.contour(mask[CR].astype(float), levels=[.5], colors=['#FFD400'], linewidths=.8, linestyles='--')
    if value is not None:
        ax.text(.04, .04, f'{0.0 if abs(value) < 0.005 else value:.2f}', transform=ax.transAxes, fontsize=sp.FONT, color='white',
                ha='left', va='bottom', bbox=dict(boxstyle='round,pad=0.15', fc='black', ec='none', alpha=.75))
    if bar:  # scale bar in the black corner outside the field of view
        n = 2 * HALF
        ax.plot([n - 6 - BAR_PX, n - 6], [n - 7, n - 7], color='white', lw=1.6, solid_capstyle='butt', gid='scalebar')
        ax.text(n - 6 - BAR_PX / 2, n - 10, f'{BAR_PX} px', color='white', fontsize=sp.FONT, ha='center', va='bottom',
                bbox=dict(boxstyle='round,pad=0.12', fc='black', ec='none', alpha=.75))
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_linewidth(sp.MIN_LW); sp_.set_color('#777777')


orig = z['ref_lam1']
# a: full fundus and clean crop
x_grid = left_w + sep + lab_w
fs_ = left_w - 0.12
axf = ax_at(0.05, top_h, fs_, fs_)
full = disp(orig).copy(); full[~fov] = 0
axf.imshow(full, interpolation='lanczos')
axf.add_patch(Rectangle((c0 - .5, r0 - .5), 2 * HALF, 2 * HALF, fill=False, ec='#FFD400', lw=1.0))
axf.set_xticks([]); axf.set_yticks([])
for sp_ in axf.spines.values(): sp_.set_visible(False)
label(0.05 + fs_ / 2, top_h - 0.04, 'Full image')
fig.text(0.02 / W, 1 - 0.04 / H, 'a', fontsize=sp.LABEL, fontweight='bold', ha='left', va='top')
yc = top_h + 2 * (s + gap)  # aligned with the third row of panel b
axc = ax_at(0.05 + (fs_ - s) / 2, yc, s, s)
show_crop(axc, orig, value=contrast(orig), bar=True)
label(0.05 + fs_ / 2, yc - 0.04, 'Clean input')

# b: noisy inputs and reconstructions
fig.text((x_grid - lab_w) / W, 1 - 0.04 / H, 'b', fontsize=sp.LABEL, fontweight='bold', ha='left', va='top')
rows = [('Noisy\ninput', 'xt'),
        ('DDIM\n' + r'($\eta$ = 0)', 'ddim'),
        ('DDPM\nseed 1', 'ddpm0'),
        ('DDPM\nseed 2', 'ddpm1')]
for ci, t in enumerate(TIMES):
    for ri, (lab, kind) in enumerate(rows):
        ax = ax_at(x_grid + ci * (s + gap), top_h + ri * (s + gap), s, s)
        if kind == 'xt':
            img = np.clip(z[f'xt_t{t}_lam1.0'] / np.sqrt(abar[t]) if f'xt_t{t}_lam1.0' in z else z[f'xt_t{t}_lam1'] / np.sqrt(abar[t]), -1, 1)
            show_crop(ax, img, value=None)
        else:
            key = {'ddim': f'pred_ddim_eta0_t{t}_lam1_rs20000000', 'ddpm0': f'pred_ddpm_etaNone_t{t}_lam1_rs20000000',
                   'ddpm1': f'pred_ddpm_etaNone_t{t}_lam1_rs20000001'}[kind]
            show_crop(ax, z[key], value=contrast(z[key]))
        if ri == 0:
            label(x_grid + ci * (s + gap) + s / 2, top_h - 0.04, f'$t$ = {t}\n(noise SD {sdfmt(SD[t])})', linespacing=1.15)
        if ci == 0:
            ax.text(-0.06, .5, lab, transform=ax.transAxes, ha='right', va='center', fontsize=sp.FONT, color=INK, linespacing=1.15)

# c: contrast-edited inputs and DDIM reconstructions at t = 318
yl = top_h + 4 * s + 3 * gap + 0.62
xs = W - 0.03 - (6 * lam_s + 5 * lam_gap + grp_gap)  # right-aligned with panel b
fig.text(0.02 / W, 1 - (yl - 0.56) / H, 'c', fontsize=sp.LABEL, fontweight='bold', ha='left', va='top')
label(xs + 1.5 * lam_s + lam_gap, yl - 0.30, 'Input', va='bottom')
label(xs + grp_gap + 4.5 * lam_s + 4 * lam_gap, yl - 0.30, r'DDIM ($\eta$ = 0), $t$ = 318', va='bottom')
lams = [0.5, 1, 1.5]
for k, (kind, lam) in enumerate([(kd, l) for kd in ('in', 'rec') for l in lams]):
    x = xs + k * (lam_s + lam_gap) + (grp_gap if kind == 'rec' else 0)
    ax = ax_at(x, yl, lam_s, lam_s)
    lk = {0.5: '0.5', 1: '1', 1.5: '1.5'}[lam]
    ref = z[f'ref_lam{lk}']
    img = ref if kind == 'in' else z[f'pred_ddim_eta0_t318_lam{lk}_rs20000000']
    show_crop(ax, img, value=contrast(img), bar=(k == 0))
    label(x + lam_s / 2, yl - 0.03, f'$\\lambda$ = {lk}')

if not REPRODUCED:
    fig.text(.99, .005, 'NOT REPRODUCED: differs from saved records', fontsize=sp.FONT, color='red', ha='right', va='bottom')
fig.savefig(OUTFILE, dpi=600)
print('wrote', OUTFILE, 'reproduced', REPRODUCED, 'crop', r0, c0, 2 * HALF)
