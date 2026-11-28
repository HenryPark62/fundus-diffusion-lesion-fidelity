"""Post hoc, exploratory: does the grading change track lesion attenuation? Saved outputs only.

Not reported as a result in the paper; supports the statement that the grade changes cannot be
traced to the measured lesion degradation (Discussion).
"""
import csv, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((ROOT / 'outputs/grader_proxy/grades.csv').open(encoding='utf-8')))
inp = {r['image_id']: r for r in rows if r['condition'] == 'input'}
rec = {r['image_id']: r for r in rows if r['condition'] == 'recon' and r['sampler'] == 'ddpm' and r['t'] == '318' and float(r['lambda']) == 1.0}
ids = sorted(inp)
assert len(ids) == 81 and set(rec) == set(ids)

m = pd.read_parquet(ROOT / 'outputs/main_evaluation/analysis/main/mechanisms_per_image.parquet')
s = m[(m.block == 'E2') & (m.model == 'A64') & (m.t == 318) & (m.eta == -1)]
print('E2 A64 t318 eta-1 rows', len(s), 'M', s.M.unique(), 'mean S', round(s.S.mean(), 4))
S = dict(zip(s.image_id, s.S))
s0 = m[(m.block == 'E2') & (m.model == 'A64') & (m.t == 0)]
S0 = dict(zip(s0.image_id, s0.S))
cur = json.loads((ROOT / 'outputs/main_evaluation/analysis/E1/image_curves.json').read_text(encoding='utf-8'))
AUC = {k.split(':')[1]: v['auc'] for k, v in cur.items() if k.startswith('A64:')}
se = sorted(S)
print('SE images with S:', len(se), 'with AUC:', len(set(se) & set(AUC)), 'in grader set:', len(set(se) & set(ids)))

E0 = np.array([float(inp[i]['expected']) for i in ids])
E1 = np.array([float(rec[i]['expected']) for i in ids])
dE = E1 - E0
isse = np.array([i in S for i in ids])
rng = np.random.default_rng(20261125)
B = 20000


def spearman(a, b):
    ra = pd.Series(a).rank().to_numpy(); rb = pd.Series(b).rank().to_numpy()
    return np.corrcoef(ra, rb)[0, 1]


def boot(fn, n):
    out = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        out.append(fn(idx))
    return np.percentile(out, [2.5, 97.5])

print('\nmean dE SE %.3f, non-SE %.3f' % (dE[isse].mean(), dE[~isse].mean()))
print('baseline expected grade: SE %.2f, non-SE %.2f' % (E0[isse].mean(), E0[~isse].mean()))
print('baseline pred grade counts SE', np.bincount([int(inp[i]['pred']) for i in np.array(ids)[isse]], minlength=5),
      'nonSE', np.bincount([int(inp[i]['pred']) for i in np.array(ids)[~isse]], minlength=5))

# SE - nonSE difference, unadjusted and adjusted for baseline expected grade
d_un = dE[isse].mean() - dE[~isse].mean()
ise, ino = np.where(isse)[0], np.where(~isse)[0]
def strat(fn):
    out = []
    for _ in range(B):
        a = rng.choice(ise, len(ise)); b = rng.choice(ino, len(ino))
        out.append(fn(np.r_[a, b]))
    return np.percentile(out, [2.5, 97.5])
print('SE - nonSE dE: %.3f' % d_un, strat(lambda ix: dE[ix][isse[ix]].mean() - dE[ix][~isse[ix]].mean()))

def adj(ix):
    X = np.c_[np.ones(len(ix)), isse[ix].astype(float), E0[ix]]
    return np.linalg.lstsq(X, dE[ix], rcond=None)[0][1]
print('SE coef adjusted for baseline E: %.3f' % adj(np.arange(81)), strat(adj))
# within baseline strata
for lo, hi in ((0, 1.5), (1.5, 2.5), (2.5, 5)):
    k = (E0 >= lo) & (E0 < hi)
    print(f'baseline E in [{lo},{hi}): SE n={np.sum(k & isse)} mean dE={dE[k & isse].mean() if np.any(k & isse) else np.nan:.3f}; '
          f'nonSE n={np.sum(k & ~isse)} mean dE={dE[k & ~isse].mean() if np.any(k & ~isse) else np.nan:.3f}')

# within SE images: dE vs lesion attenuation
idx_se = [ids.index(i) for i in se]
dse = dE[idx_se]
Sv = np.array([S[i] for i in se]); Av = np.array([AUC[i] for i in se]); E0se = E0[idx_se]
for name, v in (('S_t318', Sv), ('AUC_integrated_diff', Av)):
    r = spearman(v, dse)
    ci = boot(lambda ix: spearman(v[ix], dse[ix]), len(se))
    print(f'Spearman dE vs {name}: {r:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  (n={len(se)})')
r = spearman(E0se, dse); print('Spearman dE vs baseline E (SE):', round(r, 3))
