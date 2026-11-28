"""Fig. 5: recoverability from saved curves, no new reconstructions (writes FIGURE_DIR/fig_recoverability.png).

a: mean lesion and control PSNR across corruption time, A64 DDPM, IDRiD (40) and DDR (42);
b: per-time lesion-minus-control normalized degradation with descriptive 95% image-bootstrap bands;
c: per-image integrated lesion-control difference for A64 and A32 (IDRiD), A64 (DDR) and LED (adapter).
Bootstrap: 20,000 resamples, seed 20261023, as in the analysis scripts.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import springer_style as sp  # noqa: E402
sys.path.insert(0, str(HERE.parents[1]))
from src.utils.paths import FIGURE_DIR, REPO_ROOT  # noqa: E402

ROOT = REPO_ROOT
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
OUT = FIGURE_DIR / 'fig_recoverability.png'
T = np.array([0, 2, 5, 11, 23, 43, 77, 132, 214, 318, 427, 529, 619, 700])
betas = np.linspace(1e-4, 0.02, 1000)
abar = np.cumprod(1 - betas)


def noise_sd(t):
    return float(np.sqrt(1 - abar[t]) / np.sqrt(abar[t]))


def read(p):
    return json.loads((ROOT / p).read_text(encoding='utf-8'))


idrid = read('outputs/main_evaluation/analysis/E1/image_curves.json')
ddr = read('outputs/ddr_recoverability/analysis/image_curves.json')
led_auc = np.array([float(r['AUC']) for r in csv.DictReader(open(ROOT / 'outputs/led_stress_ddr_contrast/analysis/LED_image_AUC.csv', encoding='utf-8'))])

A64 = [v for k, v in sorted(idrid.items()) if k.startswith('A64:')]
A32 = [v for k, v in sorted(idrid.items()) if k.startswith('A32:')]
DDR = [v for k, v in sorted(ddr.items())]
assert len(A64) == 40 and len(A32) == 40 and len(DDR) == 42 and len(led_auc) == 40


def boot_ci(x, seed=20261023):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), (20000, len(x)))
    b = x[idx].mean(axis=-1) if x.ndim == 1 else x[idx].mean(axis=1)
    return np.percentile(b, [2.5, 97.5], axis=0)


sp.apply()
BLUE, ORANGE, GREEN, PURPLE, GREY = sp.BLUE, sp.ORANGE, sp.GREEN, sp.PURPLE, sp.GREY


def noise_axis(ax, ticks=(77, 318, 700)):
    top = ax.secondary_xaxis('top')
    top.set_xticks(list(ticks))
    top.set_xticklabels([f'{noise_sd(t):.2f}' if noise_sd(t) < 10 else f'{noise_sd(t):.1f}' for t in ticks])
    top.tick_params(length=2.5, pad=1.5)
    top.set_xlabel('Noise SD', labelpad=2)


fig, axes = plt.subplots(1, 3, figsize=(sp.FULL_W, 2.75), gridspec_kw={'width_ratios': [1, 1, 0.9]},
                         layout='constrained')
fig.get_layout_engine().set(w_pad=0.04, h_pad=0.03, wspace=0.06)
check = {}

# a: PSNR curves
ax = axes[0]
for rows, name, col, mk, cls in ((A64, 'IDRiD', BLUE, 'o', '--'), (DDR, 'DDR', PURPLE, '^', ':')):
    les = np.mean([r['lesion_psnr'] for r in rows], axis=0)
    con = np.mean([r['control_psnr'] for r in rows], axis=0)
    ax.plot(T, les, '-', color=col, marker=mk, ms=3.2, lw=1.2, label=f'{name} lesion')
    ax.plot(T, con, cls, color=col, lw=1.2, label=f'{name} control')  # line style, not only colour, tells the controls apart
ax.set_xlabel('Corruption time $t$'); ax.set_ylabel('PSNR (dB)')
ax.set_xticks([0, 132, 318, 529, 700]); ax.set_xlim(-20, 720)
ax.legend(loc='upper right', handlelength=2.2, borderaxespad=0.3)
noise_axis(ax)

# b: per-time lesion-minus-control degradation
ax = axes[1]
for rows, name, col, mk in ((A64, 'IDRiD (n = 40)', BLUE, 'o'), (DDR, 'DDR (n = 42)', PURPLE, '^')):
    D = np.array([r['delta'] for r in rows])
    lo, hi = boot_ci(D)
    ax.fill_between(T, lo, hi, color=col, alpha=.18, lw=0)
    ax.plot(T, D.mean(axis=0), '-', color=col, marker=mk, ms=3.2, lw=1.2, label=name)
    check['per_time_' + name.split()[0]] = D.mean(axis=0)
ax.axhline(0, color=GREY, lw=sp.MIN_LW)
ax.set_xlabel('Corruption time $t$'); ax.set_ylabel('Lesion − control degradation')
ax.set_xticks([0, 132, 318, 529, 700]); ax.set_xlim(-20, 720)
ax.legend(loc='upper left', title='A64, DDPM', handlelength=1.8, borderaxespad=0.3)
ax.set_ylim(-0.005, 0.125); ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08])
noise_axis(ax)

# c: per-image integrated difference
ax = axes[2]
groups = [('A64\nIDRiD', [r['auc'] for r in A64], BLUE, 'o'), ('A32\nIDRiD', [r['auc'] for r in A32], ORANGE, 's'),
          ('A64\nDDR', [r['auc_delta'] for r in DDR], PURPLE, '^'), ('LED\nadapter', led_auc, GREEN, 'D')]
rng = np.random.default_rng(0)  # horizontal jitter only
for i, (lab, vals, col, mk) in enumerate(groups):
    v = np.asarray(vals, float)
    ax.scatter(i + rng.uniform(-.17, .17, len(v)), v, s=9, color=col, alpha=.5, marker=mk, lw=0)
    lo, hi = boot_ci(v, 20261108 if lab.startswith('LED') else 20261023)  # LED analysis used seed 20261108
    ax.errorbar(i, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], fmt='_', color='black', ms=12, mew=1.4, elinewidth=1.0, capsize=2.5)
    check['auc_' + lab.replace('\n', ' ')] = (v.mean(), lo, hi, int((v > 0).sum()))
ax.axhline(0, color=GREY, lw=sp.MIN_LW)
ax.set_xticks(range(4)); ax.set_xticklabels([g[0] for g in groups])
ax.set_ylabel('Integrated difference')
ax.set_xlim(-.6, 3.6)

sp.place_letters(fig, axes, ['a', 'b', 'c'])
fig.savefig(OUT, dpi=600)
for k, v in check.items():
    print(k, np.round(v, 4) if not isinstance(v, tuple) else (round(v[0], 4), np.round(v[1], 4), np.round(v[2], 4), v[3]))
print('wrote', OUT)
