"""Pre-specified analysis of the DDR A64 recoverability endpoint (AUC_Delta).

Full mode (default) requires every planned job to be complete and audited, then writes
outputs/ddr_recoverability/analysis/{summary.json,image_curves.json,SUMMARY.md}.

--dry-run only checks that the code path executes on completed jobs (images with
complete forward sets on a possibly reduced t grid). It writes to analysis_dryrun/ and
prints coverage counts only; its numbers are not results.
"""
import _pathfix
import argparse, hashlib, json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from src.diffusion.schedules import LinearBetaSchedule
from run_main_evaluation import sha, read, atomic_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/ddr_recoverability'
MIN2 = ROOT / 'outputs/main_evaluation'
RR = ROOT / 'outputs/led_stress_ddr_contrast'
SEED = 20261023
B = 20000
DDR_CONTRAST_TIMES = [0, 77, 132, 318, 700]


def boot(vals):
    vals = np.asarray(vals, float); n = len(vals)
    ix = np.random.default_rng(SEED).integers(0, n, size=(B, n))
    means = vals[ix].mean(axis=1)
    loo = None
    if n > 1:
        l = (vals.sum() - vals) / (n - 1)
        loo = [float(l.min()), float(l.max())]
    return {'n_images': n, 'mean': float(vals.mean()), 'ci95': np.quantile(means, [.025, .975]).tolist(),
            'positive_images': int((vals > 0).sum()), 'leave_one_image_out_range': loo,
            'bootstrap': {'resamples': B, 'seed': SEED, 'unit': 'image'}}


def auc_delta(pl, pc, logs):
    pl = np.asarray(pl, float); pc = np.asarray(pc, float); logs = np.asarray(logs, float)
    assert np.isfinite(pl).all() and np.isfinite(pc).all() and abs(pl[0]) > 1e-8 and abs(pc[0]) > 1e-8
    delta = (1 - pl / pl[0]) - (1 - pc / pc[0]); order = np.argsort(logs)
    v = float(np.trapezoid(delta[order], logs[order]) / np.ptp(logs))
    check = sum((delta[order][k] + delta[order][k+1]) / 2 * (logs[order][k+1] - logs[order][k]) for k in range(len(logs)-1)) / np.ptp(logs)
    assert abs(v - check) < 1e-12
    return v, delta


def load_records(jobs, full):
    folder = OUT / 'records/E1_DDR/A64'
    data = {}; digest = hashlib.sha256()
    for j in sorted(jobs, key=lambda j: j['job_id']):
        p = folder / (j['job_id'] + '.json')
        if not p.exists():
            assert not full, ('missing record', j['job_id'])
            continue
        raw = p.read_bytes(); r = json.loads(raw)
        assert r['job'] == j, ('job mismatch', p)
        if full:
            assert sha(r['output_file']) == r['output_sha256'], ('output hash', p)
        digest.update(raw)
        data[j['image_id'], j['t'], j['forward_index']] = r
    return data, digest.hexdigest()


def curves(data, iid, grid, forwards, lesion_filter=None):
    pl, pc = [], []
    for t in grid:
        per_f_l, per_f_c = [], []
        for f in forwards:
            ms = [m for m in data[iid, t, f]['metrics'] if lesion_filter is None or m['lesion_id'] in lesion_filter]
            assert ms
            for m in ms:
                assert m['lesion']['psnr'] is not None and m['control']['psnr'] is not None, ('infinite PSNR', iid, t, f)
            # Average over lesions first, then forward draws (frozen E1 rule).
            per_f_l.append(np.mean([m['lesion']['psnr'] for m in ms])); per_f_c.append(np.mean([m['control']['psnr'] for m in ms]))
        pl.append(float(np.mean(per_f_l))); pc.append(float(np.mean(per_f_c)))
    return pl, pc


def ddr_contrast_qc(data):
    """Same input/seeds: DDR forward0/reverse0 vs the DDR contrast experiment lambda=1 reverse0 (selected lesion only)."""
    rows = []
    for line in (RR / 'jobs.jsonl').read_text().splitlines():
        j = json.loads(line)
        if j['first_block'] != 'DDR_contrast' or j['lambda'] != 1.0 or j['reverse_index'] != 0: continue
        key = (j['image_id'], j['t'], 0)
        p = RR / 'records' / j['first_block'] / j['model'] / (j['job_id'] + '.json')
        if key not in data or not p.exists(): continue
        old = read(p); mine = data[key]
        assert mine['job']['forward_seed'] == j['forward_seed'] and mine['job']['reverse_seed'] == j['reverse_seed']
        o = {m['lesion_id']: m for m in old['metrics']}[j['lesion_id']]
        n = {m['lesion_id']: m for m in mine['metrics']}[j['lesion_id']]
        rows.append(dict(image_id=j['image_id'], lesion_id=j['lesion_id'], t=j['t'],
                         lesion_psnr_abs_diff=abs(o['lesion']['psnr'] - n['lesion']['psnr']),
                         control_psnr_abs_diff=abs(o['control']['psnr'] - n['control']['psnr']),
                         same_input_sha=old['input_sha256'] == mine['input_float32_sha256']))
    return dict(pairs=len(rows), max_lesion_psnr_abs_diff=max([r['lesion_psnr_abs_diff'] for r in rows], default=None),
                max_control_psnr_abs_diff=max([r['control_psnr_abs_diff'] for r in rows], default=None),
                identical_inputs=sum(r['same_input_sha'] for r in rows), rows=rows)


def fmt(x): return 'NA' if x is None else f'{x:.4f}'


def main(dry):
    design = read(OUT / 'design.json'); cohort = read(OUT / 'cohort.json')
    jobs = [json.loads(l) for l in (OUT / 'jobs.jsonl').read_text().splitlines()]
    if not dry:
        for path, h in read(OUT / 'plan_hashes.json').items():
            assert sha(path) == h, ('plan hash mismatch', path)
    grid = design['t_grid']; F = list(range(design['forward_draws']))
    data, digest = load_records(jobs, full=not dry)
    if not dry:
        assert len(data) == len(jobs) == len(design['cohort']['images']) * len(grid) * len(F)
    eligible = {}
    for l in cohort['lesions']:
        if l['recoverability_eligible']: eligible.setdefault(l['image_id'], set()).add(l['lesion_id'])
    strict = {l['lesion_id'] for l in cohort['lesions'] if l['recoverability_eligible'] and l['contrast_rule_recoverability_flag']}
    for (iid, t, f), r in data.items():
        assert {m['lesion_id'] for m in r['metrics']} == eligible[iid], ('lesion set', iid)
    torch.set_num_threads(1)
    if dry:
        # Use only images with all forwards at every observed t; reduced grid allowed.
        use_grid = [t for t in grid if all((i, t, f) in data for i in [sorted({k[0] for k in data})[0]] for f in F)] if data else []
        images = sorted({k[0] for k in data if all((k[0], t, f) in data for t in use_grid for f in F)})
        assert len(use_grid) >= 2 and images, 'Not enough completed jobs for a dry run'
    else:
        use_grid = grid; images = sorted(design['cohort']['images'])
    logs = LinearBetaSchedule().log_snr(torch.tensor(use_grid)).numpy().astype(float)
    per_image = {}; prim = []; sec = []
    for iid in images:
        pl, pc = curves(data, iid, use_grid, F)
        v, delta = auc_delta(pl, pc, logs)
        per_image[iid] = {'auc_delta': v, 'lesions': len(eligible[iid]), 'lesion_psnr': pl, 'control_psnr': pc, 'delta': delta.tolist()}
        prim.append(v)
        sl = eligible[iid] & strict
        if sl:
            v2, _ = auc_delta(*curves(data, iid, use_grid, F, sl), logs)
            per_image[iid]['auc_delta_strict_subset'] = v2; sec.append(v2)
    primary = boot(prim)
    primary['success_criterion'] = design['success_criterion']
    primary['replicated_direction'] = bool(primary['ci95'][0] > 0)
    strict_summary = boot(sec)
    strict_summary['lesions'] = len(strict)
    quality = []
    for t in use_grid:
        rs = [data[i, t, 0] for i in images]
        quality.append({'t': t, 'images': len(rs), 'psnr': float(np.mean([r['whole_image']['all_pixels']['psnr'] for r in rs])),
                        'fov_psnr': float(np.mean([r['whole_image']['fov']['psnr'] for r in rs])),
                        'ssim': float(np.mean([r['whole_image']['ssim'] for r in rs]))})
    qc = ddr_contrast_qc(data)
    idrid = read(MIN2 / 'analysis/E1/summary.json')['primary_DDPM_5forward_AUC']['A64']
    result = {'mode': 'dry_run_not_results' if dry else 'final', 'utc': datetime.now(timezone.utc).isoformat(),
              'records_used': len(data), 'records_planned': len(jobs), 'record_json_digest': digest,
              't_grid_used': use_grid, 'images': images, 'lesions': sum(len(eligible[i]) for i in images),
              'primary_A64_DDR_AUC_delta': primary, 'secondary_strict_lesion_subset': strict_summary,
              'secondary_forward0_whole_image_quality': quality, 'qc_vs_ddr_contrast_experiment': qc,
              'reference_IDRiD_A64_E1': {'mean': idrid['mean'], 'ci95': idrid['ci95'], 'positive_images': idrid['positive_images'],
                                         'images': idrid['images'], 'note': 'different images; no paired test'},
              'analysis_script_sha256': sha(__file__), 'plan_hashes_sha256': sha(OUT / 'plan_hashes.json')}
    dest = OUT / ('analysis_dryrun' if dry else 'analysis')
    dest.mkdir(parents=True, exist_ok=True)
    atomic_json(dest / 'summary.json', result)
    atomic_json(dest / 'image_curves.json', per_image)
    p, s = primary, strict_summary
    md = [f"# DDR A64 recoverability (AUC_Delta) replication{' (DRY RUN: not results)' if dry else ''}", '',
          f"- Records used: {len(data)}/{len(jobs)}, images {len(images)}, lesions {result['lesions']}, t grid {len(use_grid)} points",
          f"- Primary endpoint, mean AUC_Delta: {fmt(p['mean'])}, 95% image-bootstrap interval [{fmt(p['ci95'][0])}, {fmt(p['ci95'][1])}] ({B} resamples, seed {SEED})",
          f"- Positive images: {p['positive_images']}/{p['n_images']}",
          f"- Leave-one-image-out mean range: " + ('NA' if p['leave_one_image_out_range'] is None else f"[{fmt(p['leave_one_image_out_range'][0])}, {fmt(p['leave_one_image_out_range'][1])}]"),
          f"- Planned criterion (95% lower bound > 0) met: {'yes' if p['replicated_direction'] else 'no'}",
          f"- Secondary: only the {s['lesions']} lesions eligible under the contrast-experiment rule, mean {fmt(s['mean'])} [{fmt(s['ci95'][0])}, {fmt(s['ci95'][1])}], positive {s['positive_images']}/{s['n_images']}",
          f"- Reproducibility QC (same inputs and seeds as the DDR contrast experiment, lambda = 1, reverse seed 0): {qc['pairs']} pairs, maximum lesion PSNR difference {qc['max_lesion_psnr_abs_diff']}",
          f"- Reference (IDRiD A64; different images, no paired comparison): {fmt(idrid['mean'])} [{fmt(idrid['ci95'][0])}, {fmt(idrid['ci95'][1])}], positive {idrid['positive_images']}/{idrid['images']}",
          f"- Reference (preliminary small model, 42 DDR images, 2,000 resamples): 0.0205 [0.0136, 0.0269]", '',
          'AUC_Delta is an operational score built from normalized decibel values; it does not directly measure clinical information loss.']
    (dest / 'SUMMARY.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    if dry:
        print(json.dumps({'dry_run_executed': True, 'records_used': len(data), 'images': len(images), 't_points': len(use_grid),
                          'outputs': [str(dest / n) for n in ['summary.json', 'image_curves.json', 'SUMMARY.md']]}), flush=True)
    else:
        print('\n'.join(md), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run', action='store_true')
    main(ap.parse_args().dry_run)
