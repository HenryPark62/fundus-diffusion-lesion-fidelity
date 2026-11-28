"""Figs. 6 and 7: contrast response (writes FIGURE_DIR/fig_mechanisms_v2.png and fig_external_v2.png).

Reads mechanism_curves.json (scripts/analyze_main_evaluation.py) and contrast_summary.json
(scripts/analyze_led_stress_ddr_contrast.py); no values are recomputed.
"""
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
A = ROOT / 'outputs/main_evaluation/analysis/main'
EXT = ROOT / 'outputs/led_stress_ddr_contrast/analysis'
FIG = FIGURE_DIR
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, PURPLE = sp.BLUE, sp.ORANGE, sp.PURPLE  # tab10, as in the earlier figure versions


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))


# noise SD of x_t / sqrt(abar_t) for linear beta 1e-4..0.02, 1000 steps (float64)
betas = np.linspace(1e-4, 0.02, 1000, dtype=np.float64)
abar = np.cumprod(1 - betas)
def noise_sd(t): return float(np.sqrt(1 - abar[t]) / np.sqrt(abar[t]))


sp.apply()
plotted = {}  # (figure, panel, label) -> list of (x, y, lo, hi)


def noise_axis(ax, ticks=(77, 214, 318, 529, 700)):
    top = ax.secondary_xaxis('top')
    top.set_xticks(list(ticks))
    top.set_xticklabels([f'{noise_sd(t):.2f}' if noise_sd(t) < 10 else f'{noise_sd(t):.1f}' for t in ticks])
    top.tick_params(length=2.5, pad=1.5)
    top.set_xlabel('Noise SD', labelpad=2)
    return top


def series(ax, rows, x, label, color, marker, key):
    rows = sorted(rows, key=lambda r: r[x])
    xx = np.array([r[x] for r in rows], float); yy = np.array([r['mean'] for r in rows])
    lo = np.array([r['ci95'][0] for r in rows]); hi = np.array([r['ci95'][1] for r in rows])
    ax.fill_between(xx, lo, hi, color=color, alpha=.16, lw=0)
    line, = ax.plot(xx, yy, '-', marker=marker, label=label, color=color, ms=3.6, lw=1.2, mec='white', mew=.5)
    plotted[key] = dict(x=line.get_xdata().tolist(), y=line.get_ydata().tolist(), lo=lo.tolist(), hi=hi.tolist(), rows=rows)


def mechanisms():
    curves = read(A / 'mechanism_curves.json')
    fig, axes = plt.subplots(2, 2, figsize=(sp.FULL_W, 5.2), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.08, hspace=0.06)
    ylab = {'S': 'Sensitivity $S$', 'Udiff': 'Reverse variability'}
    for ax, metric, let in zip(axes[0], ['S', 'Udiff'], ['(a)', '(b)']):
        rows = [r for r in curves if r['block'] == 'E2' and r['model'] == 'A64' and r['metric'] == metric]
        series(ax, rows, 't', 'A64 (40 images), DDPM', BLUE, 'o', ('mech', let, 'A64'))
        ax.axhline(0, color='#888888', lw=sp.MIN_LW, zorder=0)
        ax.set_xlabel('Corruption time $t$'); ax.set_ylabel(ylab[metric])
        ax.set_xlim(-15, 715)
        ax.legend(loc='upper right')
        noise_axis(ax)
    for ax, metric, let in zip(axes[1], ['S', 'Udiff'], ['(c)', '(d)']):
        for t, color, mk in [(77, ORANGE, 's'), (318, BLUE, 'o')]:
            rows = [r for r in curves if r['block'] == 'E3' and r['model'] == 'A64' and r['metric'] == metric and r['t'] == t and (metric == 'S' or r['eta'] > 0)]
            series(ax, rows, 'eta', f'$t$ = {t} (noise SD {noise_sd(t):.2f})', color, mk, ('mech', let, t))
        ax.set_xlabel(r'DDIM stochasticity $\eta$'); ax.set_ylabel(ylab[metric])
        ax.set_xlim(-0.04, 1.04); ax.set_xticks([0, .25, .5, .75, 1])
        if metric == 'S':
            ax.set_ylim(0, 1.05)
        if metric == 'S':  # in the empty gap between the t = 77 and t = 318 bands
            ax.legend(loc='center right', bbox_to_anchor=(0.995, 0.585))
        else:
            ax.legend(loc='upper left')
    sp.place_letters(fig, list(axes.flat), ['a', 'b', 'c', 'd'])
    fig.savefig(FIG / 'fig_mechanisms_v2.png', dpi=600)
    plt.close(fig)
    return curves


def external():
    s = read(EXT / 'contrast_summary.json')
    summaries = s['summaries']
    fig, axs = plt.subplots(1, 2, figsize=(sp.FULL_W, 2.8), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.03, wspace=0.08)
    spec = [('IDRiD', 'A64', BLUE, 'o', 'IDRiD, A64 (14 images)'),
            ('IDRiD', 'LED', ORANGE, 's', 'IDRiD, LED (14 images)'),
            ('DDR', 'A64', PURPLE, '^', 'DDR, A64 (14 images)')]
    ylab = {'S': 'Sensitivity $S$', 'L': 'Separation $L$'}
    for ax, metric, let in zip(axs, ['S', 'L'], ['(a)', '(b)']):
        for dataset, model, color, mk, label in spec:
            rr = sorted([r for r in summaries if r['dataset'] == dataset and r['model'] == model and r['metric'] == metric], key=lambda r: r['t'])
            xx = [r['t'] for r in rr]; yy = np.array([r['mean'] for r in rr])
            lo = np.array([r['ci95'][0] for r in rr]); hi = np.array([r['ci95'][1] for r in rr])
            cont = ax.errorbar(xx, yy, yerr=[yy - lo, hi - yy], marker=mk, ms=4, capsize=2.5, lw=1.2, elinewidth=.9,
                               capthick=.9, color=color, mec='white', mew=.5, label=label)
            line = cont.lines[0]
            plotted[('ext', let, dataset, model)] = dict(x=list(map(float, line.get_xdata())), y=list(map(float, line.get_ydata())), lo=lo.tolist(), hi=hi.tolist(), rows=rr)
        ax.axhline(0, color='#888888', lw=sp.MIN_LW, zorder=0)
        ax.set_xlabel('Corruption time $t$'); ax.set_ylabel(ylab[metric])
        ax.set_xlim(-25, 725); ax.set_xticks(range(0, 701, 100))
        ax.set_ylim(-0.08, 1.1)
        noise_axis(ax, ticks=(77, 318, 700))
    axs[1].legend(loc='upper right')
    sp.place_letters(fig, list(axs), ['a', 'b'])
    fig.savefig(FIG / 'fig_external_v2.png', dpi=600)
    plt.close(fig)
    return summaries


def verify(curves, summaries):
    maxd = 0.0; n = 0
    for key, d in plotted.items():
        for x, y, lo, hi, r in zip(d['x'], d['y'], d['lo'], d['hi'], d['rows']):
            xr = r['eta'] if (key[0] == 'mech' and key[1] in ('(c)', '(d)')) else r['t']
            maxd = max(maxd, abs(y - r['mean']), abs(lo - r['ci95'][0]), abs(hi - r['ci95'][1]), abs(x - xr)); n += 1
    print('points verified', n, 'max |plotted - JSON|', maxd)
    def pt(key, x):
        d = plotted[key]; return d['y'][d['x'].index(x)]
    checks = {
        'S A64 DDPM t318': (pt(('mech', '(a)', 'A64'), 318.0), 0.2085),
        'ext IDRiD A64 S t0': (pt(('ext', '(a)', 'IDRiD', 'A64'), 0.0), 1.0020),
        'ext IDRiD LED S t0': (pt(('ext', '(a)', 'IDRiD', 'LED'), 0.0), 0.6711),
        'ext DDR A64 S t0': (pt(('ext', '(a)', 'DDR', 'A64'), 0.0), 0.9400),
        'ext IDRiD LED S t318': (pt(('ext', '(a)', 'IDRiD', 'LED'), 318.0), 0.2855),
    }
    for k, (v, ref) in checks.items():
        print(f'{k}: plotted {v:.6f} vs expected {ref} -> {"OK" if abs(v - ref) < 5e-5 else "MISMATCH"}')
    print('noise SD:', {t: round(noise_sd(t), 3) for t in (77, 132, 214, 318, 529, 700)})
    print('series sizes:', {str(k): len(v['x']) for k, v in plotted.items()})


if __name__ == '__main__':
    c = mechanisms(); s = external(); verify(c, s)
