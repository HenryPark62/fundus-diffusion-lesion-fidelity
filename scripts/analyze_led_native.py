"""Prespecified analysis of the native-input LED experiment.

Read-only on records.  Writes JSON + a Markdown summary to
outputs/led_native/analysis/.  By default refuses to compute
estimates unless every primary (P14) job is complete; --status-only prints
completion counts.  Estimators reuse analyze_main_evaluation.contrast_stats
and auc_delta unchanged.
"""
import _pathfix
import argparse, json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from run_main_evaluation import read, sha, atomic_json
from analyze_main_evaluation import contrast_stats, auc_delta

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/led_native'
STRESS = ROOT / 'outputs/led_stress_ddr_contrast'
B = 20000
SEED = 20261111
SEVERITIES = [0, 1, 2, 3]


def boot(values):
    a = np.asarray(values, float); a = a[np.isfinite(a)]
    if len(a) == 0:
        return dict(n=0)
    idx = np.random.default_rng(SEED).integers(0, len(a), (B, len(a)))
    m = a[idx].mean(axis=1)
    return dict(n=int(len(a)), mean=float(a.mean()), median=float(np.median(a)),
                ci95=np.quantile(m, [.025, .975]).tolist(),
                ci_bonferroni3=np.quantile(m, [.05 / 6, 1 - .05 / 6]).tolist(),
                positive=int((a > 0).sum()), negative=int((a < 0).sum()))


def classify(summary, interval='ci_bonferroni3'):
    if summary.get('n', 0) == 0:
        return 'not_estimable'
    lo, hi = summary[interval]
    return 'negative' if hi < 0 else ('positive' if lo > 0 else 'inconclusive')


def num(v):
    return np.nan if v is None else float(v)


def load(blocks):
    jobs = [json.loads(s) for s in (OUT / 'jobs.jsonl').read_text(encoding='utf-8').splitlines()]
    status = {}; rows = []; rec = []; whole = []; audit = []
    for j in jobs:
        status.setdefault(j['block'], [0, 0]); status[j['block']][1] += 1
        p = OUT / 'records' / j['block'] / (j['job_id'] + '.json')
        if not p.exists():
            continue
        r = read(p); assert r['job'] == j, 'record/job mismatch'
        status[j['block']][0] += 1
        if j['block'] not in blocks:
            continue
        pr = r['primary']
        base = dict(block=j['block'], image_id=j['image_id'], lesion_id=j['lesion_id'], severity=j['severity'],
                    draw=j['draw_index'], lam=j['lambda'], seed=j['native_index'])
        rows.append(dict(base, c=pr['input_contrast'], c_native=pr['native_input_contrast'], y=pr['output_contrast']))
        audit.append(dict(base, **r['input_range']))
        if j['lambda'] == 1.0:
            for m in r['recoverability']:
                rec.append(dict(base, rec_lesion=m['lesion_id'], P_l=num(m['lesion']['psnr']), P_c=num(m['control']['psnr']),
                                Pin_l=num(m['input_lesion']['psnr']), Pin_c=num(m['input_control']['psnr'])))
            w = r['whole_image']
            whole.append(dict(base, out_psnr=num(w['output_fov']['psnr']), in_psnr=num(w['input_fov']['psnr']),
                              out_ssim=w['output_ssim'], in_ssim=w['input_ssim']))
    return jobs, status, pd.DataFrame(rows), pd.DataFrame(rec), pd.DataFrame(whole), pd.DataFrame(audit)


def contrast_table(df):
    out = []
    for (block, iid, lid, s, d), g in df.groupby(['block', 'image_id', 'lesion_id', 'severity', 'draw']):
        g = g.sort_values(['lam', 'seed'])
        lams = sorted(g.lam.unique()); assert lams == [0.5, 1.0, 1.5], (iid, s, d)
        seeds = sorted(g.seed.unique())
        x = np.array([g[g.lam == l].c.iloc[0] for l in lams])
        y = np.array([[g[(g.lam == l) & (g.seed == r)].y.iloc[0] for r in seeds] for l in lams])
        assert y.shape == (3, len(seeds)) and len(seeds) >= 2
        st = contrast_stats(x, y)
        xin = np.array([g[g.lam == l].c_native.iloc[0] for l in lams])
        sin = contrast_stats(x, xin[:, None], deterministic=True)
        out.append(dict(block=block, image_id=iid, lesion_id=lid, severity=s, draw=d, seeds=len(seeds),
                        S=st['S'], Udiff=st['Udiff'], L=st['L'], S_in=sin['S'], S_restore=st['S'] - sin['S']))
    t = pd.DataFrame(out)
    return t.groupby(['block', 'image_id', 'lesion_id', 'severity'])[['S', 'Udiff', 'L', 'S_in', 'S_restore']].mean().reset_index()


def per_severity(img, metrics):
    res = {}
    for s in SEVERITIES:
        g = img[img.severity == s]
        res[str(s)] = {m: boot(g[m]) for m in metrics}
    return res


def paired_change(img, metric, s_hi, s_lo=0):
    w = img.pivot(index='image_id', columns='severity', values=metric)
    return boot((w[s_hi] - w[s_lo]).to_numpy())


def auc_table(rec):
    vals = []
    for iid, g in rec.groupby('image_id'):
        m = g.groupby('severity')[['P_l', 'P_c', 'Pin_l', 'Pin_c']].mean().reindex(SEVERITIES)
        assert not m[['P_l', 'P_c']].isna().any().any(), iid
        auc = auc_delta(m.P_l.to_numpy(), m.P_c.to_numpy(), np.array(SEVERITIES, float))
        gain = ((m.P_l - m.Pin_l) - (m.P_c - m.Pin_c)).loc[[1, 2, 3]].mean()
        vals.append(dict(image_id=iid, AUC_native=auc, restoration_gain_difference=float(gain),
                         **{f'P_lesion_s{s}': float(m.P_l[s]) for s in SEVERITIES},
                         **{f'P_control_s{s}': float(m.P_c[s]) for s in SEVERITIES}))
    return pd.DataFrame(vals)


def reference_table(whole):
    m = whole.groupby(['image_id', 'severity'])[['out_psnr', 'in_psnr', 'out_ssim', 'in_ssim']].mean().reset_index()
    m['psnr_gain'] = m.out_psnr - m.in_psnr; m['ssim_gain'] = m.out_ssim - m.in_ssim
    res = {}
    for s in SEVERITIES:
        g = m[m.severity == s]
        res[str(s)] = dict(output_fov_psnr=boot(g.out_psnr), input_fov_psnr=boot(g.in_psnr) if s else 'identity (mask only)',
                           output_ssim=boot(g.out_ssim), input_ssim=boot(g.in_ssim),
                           psnr_gain=boot(g.psnr_gain) if s else None, ssim_gain=boot(g.ssim_gain) if s else None)
    return m, res


def stress_bridge(images_lesions):
    """Descriptive: S at stress-test external t=0 (16 seeds) on the same lesions."""
    folder = STRESS / 'records/LED_contrast/LED'
    rows = []
    for p in folder.glob('*.json'):
        r = read(p); j = r['job']
        if j['t'] != 0 or j['lesion_id'] not in images_lesions:
            continue
        m = r['metrics'][0]
        rows.append(dict(lesion_id=j['lesion_id'], lam=j['lambda'], seed=j['reverse_index'], c=m['input_contrast'], y=m['output_contrast']))
    d = pd.DataFrame(rows); out = {}
    if d.empty:
        return out
    for lid, g in d.groupby('lesion_id'):
        seeds = sorted(g.seed.unique())
        x = np.array([g[g.lam == l].c.iloc[0] for l in [0.5, 1.0, 1.5]])
        y = np.array([[g[(g.lam == l) & (g.seed == r)].y.iloc[0] for r in seeds] for l in [0.5, 1.0, 1.5]])
        out[lid] = contrast_stats(x, y)['S']
    return out


def main(status_only, allow_partial):
    design = read(OUT / 'design.json')
    for p, h in read(OUT / 'plan_hashes.json').items():
        assert sha(p) == h, f'Plan hash mismatch: {p}'
    jobs, status, *_ = load(blocks=())
    counts = {b: dict(completed=v[0], total=v[1]) for b, v in status.items()}
    print(json.dumps(counts, indent=2))
    if status_only:
        return
    p_done = counts['P14_contrast']['completed'] == counts['P14_contrast']['total']
    s_done = counts['S26_contrast']['completed'] == counts['S26_contrast']['total']
    if not p_done and not allow_partial:
        raise SystemExit('Primary block incomplete: estimates are not computed (use --status-only, or --allow-partial for a flagged debug view).')
    A = OUT / 'analysis'; A.mkdir(exist_ok=True)
    result = dict(utc=datetime.now(timezone.utc).isoformat(), plan_hashes_sha256=sha(OUT / 'plan_hashes.json'),
                  completion=counts, partial=not p_done, bootstrap=dict(resamples=B, seed=SEED, unit='image'),
                  input_range_audit_preregistered=read(OUT / 'input_range_audit.json')['by_block_severity'])
    populations = [('P14', ['P14_contrast'])] + ([('All40', ['P14_contrast', 'S26_contrast'])] if s_done else [])
    if not s_done:
        result['All40'] = 'S26 incomplete: secondary 40-image analysis not reported'
    for name, blocks in populations:
        _, _, df, rec, whole, audit = load(blocks=tuple(blocks))
        img = contrast_table(df)
        aucs = auc_table(rec)
        ref_img, ref = reference_table(whole)
        primary = dict(
            E1_delta_S_s3_minus_s0=paired_change(img, 'S', 3),
            E2_AUC_native=boot(aucs.AUC_native),
            E3_delta_Udiff_s3_minus_s0=paired_change(img, 'Udiff', 3))
        res = dict(images=int(img.image_id.nunique()),
                   gate_native_reference_psnr_gain_s3=ref['3']['psnr_gain'],
                   gate_pass=bool(ref['3']['psnr_gain'].get('n', 0) and ref['3']['psnr_gain']['ci95'][0] > 0),
                   primary=primary,
                   primary_classification={k: classify(v) for k, v in primary.items()},
                   by_severity=per_severity(img, ['S', 'S_in', 'S_restore', 'Udiff', 'L']),
                   paired_S_change={f's{s}_minus_s0': paired_change(img, 'S', s) for s in [1, 2, 3]},
                   paired_S_in_change={f's{s}_minus_s0': paired_change(img, 'S_in', s) for s in [1, 2, 3]},
                   restoration_gain_difference=boot(aucs.restoration_gain_difference),
                   lesion_control_psnr_by_severity={str(s): dict(lesion=boot(aucs[f'P_lesion_s{s}']), control=boot(aucs[f'P_control_s{s}'])) for s in SEVERITIES},
                   native_reference=ref,
                   input_range_from_records=dict(jobs=len(audit), max_value=float(audit['max'].max()), min_value=float(audit['min'].min()),
                                                 max_fraction_outside_native_range_fov=float(audit.fraction_outside_native_range_fov.max())))
        if name == 'P14':
            bridge = stress_bridge(set(img.lesion_id))
            s0 = img[img.severity == 0].set_index('lesion_id').S
            common = sorted(set(bridge) & set(s0.index))
            res['bridge_stress_test_t0'] = dict(lesions=len(common), stress_test_S_t0=boot([bridge[l] for l in common]),
                                                native_S_s0=boot([s0[l] for l in common]),
                                                native_minus_stress=boot([s0[l] - bridge[l] for l in common]),
                                                note='Descriptive; stress test used 16 seeds and N(0,0.01^2) external noise, native s0 uses 8 seeds and the fundus mask step')
        result[name] = res
        img.to_csv(A / f'{name}_contrast_per_image_severity.csv', index=False)
        aucs.to_csv(A / f'{name}_auc_per_image.csv', index=False)
        ref_img.to_csv(A / f'{name}_native_reference_per_image.csv', index=False)
    atomic_json(A / 'led_native_results.json', result)
    write_summary(A / 'LED_NATIVE_SUMMARY.md', result, design)
    print(f'Wrote {A}')


def fmt(s, k=4):
    if not isinstance(s, dict) or s.get('n', 0) == 0:
        return 'NA'
    return f"{s['mean']:.{k}f} [{s['ci95'][0]:.{k}f}, {s['ci95'][1]:.{k}f}] (n={s['n']})"


def write_summary(path, r, design):
    p = r['P14']
    L = ['# LED with native inputs: summary', '',
         f"- Created (UTC): {r['utc']}", f"- plan_hashes sha256: `{r['plan_hashes_sha256']}`",
         f"- Completion: {json.dumps(r['completion'], ensure_ascii=False)}",
         f"- Bootstrap: image level, {B:,} resamples, seed {SEED}. Brackets give 95% intervals.", '']
    if r['partial']:
        L += ['> **Warning: debugging output written before the primary block (P14) finished. Do not interpret.**', '']
    L += ['## 1. Input range audit', '',
          f"- Minimum / maximum over all recorded job inputs: {p['input_range_from_records']['min_value']:.4f} / {p['input_range_from_records']['max_value']:.4f}",
          f"- Maximum fraction of FOV values outside [-1,1]: {p['input_range_from_records']['max_fraction_outside_native_range_fov']:.4f} (adapter experiment: mean 49.98% at t=318, 93.38% at t=700)", '',
          '## 2. Native-task check (lambda = 1, FOV PSNR/SSIM against the clean image)', '',
          '| Severity | Output PSNR | Degraded-input PSNR | PSNR gain | SSIM gain |', '|---|---|---|---|---|']
    for s in map(str, SEVERITIES):
        n = p['native_reference'][s]
        L.append(f"| s{s} | {fmt(n['output_fov_psnr'], 2)} | {fmt(n['input_fov_psnr'], 2) if s != '0' else 'identical (mask only)'} | {fmt(n['psnr_gain'], 2) if s != '0' else '-'} | {fmt(n['ssim_gain']) if s != '0' else '-'} |")
    L += ['', f"- Planned gate (95% lower bound of the s3 PSNR gain > 0): **{'passed' if p['gate_pass'] else 'not passed'}**", '',
          '## 3. Contrast sensitivity by severity', '', '| Severity | S (output) | S_in (degraded input) | S - S_in | U_diff | L |', '|---|---|---|---|---|---|']
    for s in map(str, SEVERITIES):
        b = p['by_severity'][s]
        L.append(f"| s{s} | {fmt(b['S'])} | {fmt(b['S_in'])} | {fmt(b['S_restore'])} | {fmt(b['Udiff'])} | {fmt(b['L'])} |")
    L += ['', '## 4. Planned endpoints (P14, judged with 98.33% Bonferroni intervals)', '']
    for k, v in p['primary'].items():
        L.append(f"- {k}: {fmt(v)}; Bonferroni [{v['ci_bonferroni3'][0]:.4f}, {v['ci_bonferroni3'][1]:.4f}] -> {p['primary_classification'][k]}" if v.get('n') else f'- {k}: NA')
    L += ['', f"- Lesion-minus-control restoration gain difference (mean over s1-s3): {fmt(p['restoration_gain_difference'], 3)}",
          f"- Paired S changes: " + '; '.join(f"{k} {fmt(v)}" for k, v in p['paired_S_change'].items()), '']
    if 'bridge_stress_test_t0' in p:
        b = p['bridge_stress_test_t0']
        L += ['## 5. Link to the adapter experiment at t=0 (descriptive)', '',
              f"- Adapter t=0 S: {fmt(b['stress_test_S_t0'])}", f"- Native s0 S: {fmt(b['native_S_s0'])}",
              f"- Difference: {fmt(b['native_minus_stress'])}", '']
    if isinstance(r.get('All40'), dict):
        a = r['All40']
        L += ['## 6. 40-image descriptive extension (draw and seed counts differ between blocks)', '']
        for k, v in a['primary'].items():
            L.append(f'- {k}: {fmt(v)}')
    else:
        L += ['## 6. 40-image descriptive extension', '', f"- {r.get('All40')}"]
    L += ['', '## Decision rules (copied from design.json)', '']
    for k, v in design['interpretation_rules'].items():
        if isinstance(v, list):
            L += [f'- {x}' for x in v]
        else:
            L.append(f'- {k}: {v}')
    path.write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--status-only', action='store_true')
    ap.add_argument('--allow-partial', action='store_true')
    a = ap.parse_args()
    main(a.status_only, a.allow_partial)
