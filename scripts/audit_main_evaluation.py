"""Read-only audit of frozen reconstruction artifacts; writes a new analysis cache."""
import _pathfix
import argparse
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/main_evaluation'
OLD = ROOT / 'outputs/main_cohort'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def audit(out):
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    save(out / 'audit_status.json', {'state': 'verifying_frozen_inputs'})
    for name in ['plan_hashes.json', 'runtime_lock.json']:
        for path, digest in read(SOURCE / name).items():
            assert sha(path) == digest, ('frozen hash mismatch', path)
    design = read(SOURCE / 'resolved_design.json')
    if design['inherited_method_sha256'] is not None:
        assert sha(OLD / 'PROTOCOL_KR.md') == design['inherited_method_sha256']
    assert sha(OLD / 'cohort_manifest.json') == design['cohort_manifest_sha256']
    cohort = read(OLD / 'cohort_manifest.json')
    for r in read(OLD / 'frozen_models.json'):
        assert sha(r['path']) == design['checkpoint_sha256'][r['model']]
    inputs = {}
    for r in cohort['images']:
        inputs[r['source_path']] = r['source_sha256']
        inputs[r['cache']] = r['cache_sha256']
        for m in r['mask_sources'].values():
            inputs[m['path']] = m['sha256']
    for r in cohort['lesions']:
        if 'mask_cache' in r:
            inputs[r['mask_cache']] = r['mask_cache_sha256']
    for path, digest in inputs.items():
        assert sha(path) == digest, ('input hash mismatch', path)
    jobs = [json.loads(line) for line in (SOURCE / 'jobs.jsonl').read_text().splitlines()]
    paths = {p.stem: p for p in (SOURCE / 'records').glob('*/*/*.json')}
    assert len(paths) == len(jobs) == 79900
    assert set(paths) == {j['job_id'] for j in jobs}
    runtime_hash = sha(SOURCE / 'runtime_lock.json')
    image_indices = {r['image_id']: r['seed_index'] for r in cohort['images']}
    eligible = {}
    for l in cohort['lesions']:
        if l['recoverability_eligible']:
            eligible.setdefault(l['image_id'], set()).add(l['lesion_id'])

    def worker(j):
        path = paths[j['job_id']]
        raw = path.read_bytes()
        r = json.loads(raw)
        assert r['job'] == j, ('job mismatch', path)
        assert path.parent.name == j['model'] and path.parent.parent.name == j['first_block']
        target = path.with_suffix('.npz')
        assert Path(r['output_file']).resolve() == target.resolve()
        assert sha(target) == r['output_sha256'], ('output hash mismatch', target)
        assert r['runtime_lock_sha256'] == runtime_hash
        assert r['terminal_index'] == -1
        expected_indices = np.linspace(j['t'], 0, j['num_steps']).astype(int).tolist()
        # Torch integer linspace can differ by one at floating rounding boundaries.
        actual = r['sampled_indices']
        assert len(actual) == j['num_steps'] and actual[0] == j['t'] and actual[-1] == 0
        assert np.max(np.abs(np.array(actual) - expected_indices)) <= 1
        assert j['forward_seed'] == 1000000 + image_indices[j['image_id']] * 100000 + j['t'] * 100 + j['forward_index']
        expected_lesions = {j['lesion_id']} if j['lesion_id'] else eligible.get(j['image_id'], set())
        assert {m['lesion_id'] for m in r['metrics']} == expected_lesions
        row = {k: v for k, v in j.items() if k not in ['used_by']}
        row['used_by'] = '|'.join(j['used_by'])
        row['eta'] = -1.0 if j['eta'] is None else float(j['eta'])
        row.update(input_sha=r['input_float32_sha256'], output_file=str(target),
                   output_sha=r['output_sha256'], json_sha=hashlib.sha256(raw).hexdigest())
        metrics = []
        for m in r['metrics']:
            flat = dict(row, lesion_id=m['lesion_id'])
            for reg in ['lesion', 'control']:
                for metric in ['psnr', 'mse', 'mae']:
                    val = m[reg][metric]
                    assert val is not None and np.isfinite(val), (path, reg, metric)
                    flat[reg + '_' + metric] = val
                assert np.isclose(m[reg]['psnr'], 10 * np.log10(4 / m[reg]['mse']), atol=1e-9)
            for metric in ['input_contrast', 'output_contrast', 'absolute_contrast_error']:
                assert np.isfinite(m[metric])
                flat[metric] = m[metric]
            assert np.isclose(abs(m['output_contrast'] - m['input_contrast']), m['absolute_contrast_error'])
            assert len(m['ring_sensitivity']) == 6
            for ring in m['ring_sensitivity']:
                prefix = f"ring{ring['width']}_{int(ring['exclude_other_GT'])}"
                flat[prefix + '_eligible'] = ring['eligible_ring_size']
                flat[prefix + '_input'] = ring['input_contrast']
                flat[prefix + '_output'] = ring['output_contrast']
                if ring['eligible_ring_size']:
                    assert np.isfinite([ring['input_contrast'], ring['output_contrast']]).all()
            metrics.append(flat)
        if r['whole_image']:
            for reg in ['all_pixels', 'fov']:
                for metric in ['psnr', 'mse', 'mae']:
                    row[reg + '_' + metric] = r['whole_image'][reg][metric]
            row['ssim'] = r['whole_image']['ssim']
        return row, metrics, target.stat().st_size

    record_rows, metric_rows, total_bytes = [], [], 0
    # Four I/O threads are ordinary file readers, not inference workers.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, (row, metrics, size) in enumerate(pool.map(worker, jobs), 1):
            record_rows.append(row)
            metric_rows.extend(metrics)
            total_bytes += size
            if n % 1000 == 0:
                status = {'state': 'verifying_outputs', 'checked': n, 'total': len(jobs),
                          'elapsed_seconds': time.monotonic() - started}
                save(out / 'audit_status.json', status)
                print(json.dumps(status), flush=True)
    records = pd.DataFrame(record_rows)
    metrics = pd.DataFrame(metric_rows)
    # Counterfactual input identity must be independent of sampler/seed/model/t.
    assert records.groupby(['image_id', 'lesion_id', 'lambda'], dropna=False).input_sha.nunique().max() == 1
    records.to_parquet(out / 'records.parquet', index=False)
    metrics.to_parquet(out / 'metrics.parquet', index=False)
    manifest = {'state': 'passed', 'records': len(records), 'metric_rows': len(metrics),
                'output_bytes_hashed': total_bytes, 'input_files_hashed': len(inputs),
                'by_block': records.groupby('first_block').size().to_dict(),
                'plan_hash': sha(SOURCE / 'plan_hashes.json'), 'runtime_hash': runtime_hash,
                'audit_script_sha256': sha(__file__),
                'records_parquet_sha256': sha(out / 'records.parquet'),
                'metrics_parquet_sha256': sha(out / 'metrics.parquet'),
                'elapsed_seconds': time.monotonic() - started,
                'checks': ['exact job coverage and metadata', 'all output NPZ SHA256',
                           'frozen plans code checkpoints source inputs', 'finite scalar metrics',
                           'PSNR analytic identity', 'input identity and seeds'],
                'limits': 'NPZ hashes verified; array contents are checked when loaded for L2; not a fresh model rerun'}
    save(out / 'audit.json', manifest)
    save(out / 'audit_status.json', manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    audit(args.out)
