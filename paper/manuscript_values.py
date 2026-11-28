"""Print the numbers of every manuscript table from the saved analysis files (no new computation).

Added for the code release. In the paper the LaTeX tables were transcribed from these files; this
script shows where each value comes from. Run from the repository root after the analysis steps:

    python paper/manuscript_values.py            # all tables
    python paper/manuscript_values.py primary    # one table (names: see TABLES at the bottom)

Table A1 is read from TABLE_DIR/per_time_lesion_control.json (paper/per_time_lesion_control.py);
Tables A7 and A8 are written as LaTeX by paper/make_tables_a7_a8.py.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.paths import TABLE_DIR  # noqa: E402

A = ROOT / 'outputs/main_evaluation/analysis/main'
RR = ROOT / 'outputs/led_stress_ddr_contrast'
DDR = ROOT / 'outputs/ddr_recoverability/analysis'
NATIVE = ROOT / 'outputs/led_native/analysis'
GRADING = ROOT / 'outputs/grader_proxy/analysis'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def pick(records, **match):
    hits = [r for r in records if all(r.get(k) == v for k, v in match.items())]
    if len(hits) != 1:
        raise LookupError(f'{len(hits)} records for {match}')
    return hits[0]


def ci(r, key='ci95', k=4):
    lo, hi = r[key]
    return f"{r['mean']:.{k}f} [{lo:.{k}f}, {hi:.{k}f}]"


def table_primary():
    """Table 2: planned A64 primary endpoints (95% and Bonferroni 98.33% intervals)."""
    p = read(A / 'primary_endpoints.json')
    for name in ['E1_DDPM_AUC', 'E3_S_eta1_minus_eta0_t318', 'E3_Udiff_eta1_minus_eta0.25_t318']:
        r = p[name]
        print(f"{name:36s} {ci(r)}   98.33%: {ci(r, 'ci_family3')}   positive {r['positive']}/{r['n']}   "
              f"leave-one-out {r['leave_one_out_range'][0]:.4f}..{r['leave_one_out_range'][1]:.4f}")


def table_quality():
    """Table 3: A64 DDPM reconstruction quality (first forward realization)."""
    e1 = read(A / 'E1.json')
    print('t     whole PSNR  SSIM   fundus PSNR  lesion PSNR  lesion MSE')
    for t in [0, 77, 132, 318, 700]:
        w = lambda m: pick(e1['whole_quality'], model='A64', sampler='ddpm', t=t, metric=m)['mean']
        les = lambda m: pick(e1['lesion_quality'], model='A64', sampler='ddpm', t=t, metric=m)['mean']
        print(f"{t:<5d} {w('all_pixels_psnr'):10.2f}  {w('ssim'):.3f}  {w('fov_psnr'):11.2f}  {les('lesion_psnr'):11.2f}  {les('lesion_mse'):.5f}")


def mech(t, metric, block='E2', model='A64', eta=-1.0, forward_index=0):
    curves = read(A / 'mechanism_curves.json')
    rows = [r for r in curves if r['block'] == block and r['model'] == model and r['t'] == t and r['eta'] == eta
            and r['metric'] == metric and r['forward_index'] == forward_index]
    if len(rows) != 1:
        raise LookupError((block, model, t, eta, metric, len(rows)))
    return rows[0]


def table_mechanisms():
    """Table 4: A64 response to contrast manipulation under DDPM (40 images); pixel norm ratio = L2."""
    l2 = read(A / 'input_QC_and_L2.json')['L2']
    for t in [0, 77, 132, 318, 700]:
        print(f"t={t:<4d} S {ci(mech(t, 'S'))}  Udiff {ci(mech(t, 'Udiff'))}  L {ci(mech(t, 'L'))}  "
              f"pixel norm ratio {ci(pick(l2, model='A64', t=t, metric='L2'))}")


def table_external():
    """Table 5: contrast sensitivity in the 14-image supplementary cohorts (IDRiD A64 / IDRiD LED / DDR A64)."""
    s = read(RR / 'analysis/contrast_summary.json')['summaries']
    for t in [0, 77, 132, 318, 700]:
        cells = [pick(s, dataset=d, model=m, t=t, metric='S') for d, m in [('IDRiD', 'A64'), ('IDRiD', 'LED'), ('DDR', 'A64')]]
        print(f"t={t:<4d} " + '   '.join(ci(c) for c in cells))


def table_pertime():
    """Table A1: post hoc per-time lesion-minus-control degradation (run paper/per_time_lesion_control.py first)."""
    d = read(TABLE_DIR / 'per_time_lesion_control.json')
    for r in d['rows'][1:]:
        print(f"t={r['t']:<4d} noise SD {r['noise_sd']:.2f}  {r['mean']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]  positive {r['positive']}/40")
    print('mean of image AUC values (equals the primary estimate):', round(d['auc_mean_check'], 4))


def table_repeats():
    """Table A2: nested reverse-seed comparisons (14 images)."""
    rp = read(A / 'robustness_paired.json')
    for t in [77, 318]:
        for c in ['32 minus 8', '32 minus 16']:
            s = pick(rp, type='M32_minus_prefix', t=t, metric='S', contrast=c)
            u = pick(rp, type='M32_minus_prefix', t=t, metric='Udiff', contrast=c)
            print(f"t={t:<4d} {c:12s} S {ci(s)}  Udiff {ci(u)}")


def table_forward():
    """Table A3: stochasticity contrasts at t=318 for three forward realizations (14 images)."""
    e = read(A / 'eta_paired_differences.json')
    for f in [0, 1, 2]:
        s = pick(e, block='R_forward_DDIM', model='A64', t=318, forward_index=f, metric='S', contrast='1 minus 0')
        u = pick(e, block='R_forward_DDIM', model='A64', t=318, forward_index=f, metric='Udiff', contrast='1 minus 0.25')
        print(f"forward {f}: S(1)-S(0) {ci(s)}   Udiff(1)-Udiff(0.25) {ci(u)}")
    slopes = read(A / 'forward_auc.json')['slope']
    print('contrast-degradation slopes (14 times):', '; '.join(ci(pick(slopes, model='A64', forward_index=f)) for f in [0, 1, 2]))


def table_steps():
    """Table A4: full-trajectory minus 100-step cap (14 images)."""
    rp = [r for r in read(A / 'robustness_paired.json') if r['type'] == 'full_minus_100']
    for t in [132, 318, 700]:
        for eta in [0.0, 1.0]:
            s = [r for r in rp if r['t'] == t and r['metric'] == 'S' and r.get('eta') == eta]
            u = [r for r in rp if r['t'] == t and r['metric'] == 'Udiff' and r.get('eta') == eta]
            print(f"t={t:<4d} eta={eta}  S {ci(s[0]) if len(s) == 1 else s}  Udiff {ci(u[0]) if len(u) == 1 else u}")


def table_ring():
    """Table A5: ring definition, sensitivity contrast eta 1 minus 0 at t=318 (A64, threshold 1e-4)."""
    r = read(A / 'ring_eta_paired.json')
    for w in [4, 6, 8]:
        for ex in [0, 1]:
            x = pick(r, model='A64', t=318, metric='S', contrast='1 minus 0', width=w, exclude_other_GT=ex, threshold=1e-4)
            print(f"width {w} exclude other lesions {'yes' if ex else 'no '}: {ci(x)}")


def table_denominator():
    """Table A6: denominator threshold, primary A64 DDPM contrast experiment at t=318."""
    d = read(A / 'denominator_sensitivity.json')
    for th in [1e-5, 1e-4, 1e-3]:
        s = pick(d, threshold=th, block='E2', model='A64', t=318, eta=-1.0, metric='S')
        u = pick(d, threshold=th, block='E2', model='A64', t=318, eta=-1.0, metric='Udiff')
        print(f"threshold {th:g}: images {s['n']}  S {ci(s)}  Udiff {ci(u)}")


def text_values():
    """Values quoted in the text that are not in a table."""
    sl = read(A / 'E2_auc_slopes.json')
    print('contrast-degradation slope, A64 40 lesions:', ci(pick(sl['slope'], model='A64', forward_index=0)))
    adj = pick(sl['size_adjusted'], model='A64', forward_index=0)
    print('size-adjusted record (A64):', {k: v for k, v in adj.items() if k != 'note'})
    print('E1 official test subset:', json.dumps(read(A / 'E1_official_test_subset.json'))[:300])
    for r in read(A / 'sampler_paired.json'):
        if r['model'] == 'A64' and r['metric'] == 'S' and r['contrast'] == 'DDIM0 minus DDPM':
            print(f"DDIM0 minus DDPM sensitivity, t={r['t']}: {ci(r)}")
    for r in read(A / 'eta_paired_differences.json'):
        if r['block'] == 'E3' and r['model'] == 'A64' and r['t'] == 77 and r['metric'] == 'Udiff' and r['contrast'] == '1 minus 0.25':
            print(f"Udiff eta1 minus eta0.25 at t=77: {ci(r)} positive {r['positive']}/{r['n']}")
    pc = read(A / 'paired_capacity.json')
    for blk, eta in [('E2', -1.0), ('E3', 0.0)]:
        print(f'A64 minus A32 sensitivity at t=318 ({blk}, eta {eta}):', ci(pick(pc, block=blk, t=318, eta=eta, metric='S')))
    for r in read(A / 'E1.json')['paired_capacity_AUC']:
        print(f"A64 minus A32 recoverability ({r['sampler']}): {ci(r)}")
    for r in read(A / 'mixed_models.json'):
        print('mixed model', r['model'], r['metric'], 'converged' if r['converged'] else r['error'],
              round(r.get('random_intercept_variance', float('nan')), 4))
    led = read(RR / 'analysis/LED_recoverability_preliminary.json')
    print('LED integrated difference:', ci(led['LED_AUC']), 'positive', led['LED_AUC']['positive'],
          '| matched A64 single forward:', ci(led['A64_matched_forward0_AUC']))
    audit = read(RR / 'led_input_audit/audit.json')
    for r in audit['by_t']:
        if r['t'] in (0, 318, 700):
            print(f"LED adapter input audit t={r['t']}: mean out-of-range fraction {100 * r['mean_fraction_FOV_outside']:.2f}%, "
                  f"lesion PSNR {r['mean_lesion_PSNR']:.2f}")
    paired = read(RR / 'analysis/contrast_summary.json')['paired_S_changes']
    for r in paired:
        if r['contrast'] == 'S_t318_minus_t0':
            print(f"{r['dataset']} {r['model']} S(318)-S(0): {ci(r)} positive {r['positive']}/{r['n']}")
    s = read(DDR / 'summary.json')
    p, q = s['primary_A64_DDR_AUC_delta'], s['secondary_strict_lesion_subset']
    print('DDR recoverability:', ci(p), 'positive', p['positive_images'], '| strict set:', ci(q), q.get('lesions'), 'lesions')


def table_lednative():
    """Table A7 (LaTeX via paper/make_tables_a7_a8.py); key values printed here."""
    p = read(NATIVE / 'led_native_results.json')['P14']
    for s in ['0', '1', '2', '3']:
        b = p['by_severity'][s]
        print(f"severity {s}: S {ci(b['S'])}  S_in {ci(b['S_in'])}  S-S_in {ci(b['S_restore'])}  Udiff {ci(b['Udiff'])}")
    for k, v in p['primary'].items():
        print(f"{k}: {ci(v)}  Bonferroni [{v['ci_bonferroni3'][0]:.4f}, {v['ci_bonferroni3'][1]:.4f}]")


def table_grading():
    """Table A8 (LaTeX via paper/make_tables_a7_a8.py); primary value printed here."""
    g = read(GRADING / 'grader_proxy.json')
    p = g['primary']['proportion_grade_changed']
    print(f"primary (t=318 DDPM, 81 images): {100 * p['estimate']:.1f}% [{100 * p['ci95'][0]:.1f}, {100 * p['ci95'][1]:.1f}]")


TABLES = dict(primary=table_primary, quality=table_quality, mechanisms=table_mechanisms, external=table_external,
              pertime=table_pertime, repeats=table_repeats, forward=table_forward, steps=table_steps, ring=table_ring,
              denominator=table_denominator, lednative=table_lednative, grading=table_grading, text=text_values)

if __name__ == '__main__':
    names = sys.argv[1:] or list(TABLES)
    for name in names:
        print(f'\n## {name}: {TABLES[name].__doc__.splitlines()[0]}')
        try:
            TABLES[name]()
        except (FileNotFoundError, LookupError, KeyError) as exc:
            print('  not available:', repr(exc))
