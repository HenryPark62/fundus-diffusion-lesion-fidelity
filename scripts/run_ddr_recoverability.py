"""Resumable FP32 A64 E1 (recoverability) collector for the frozen DDR plan.

Reuses the main evaluation runner's metric, commit and completion helpers.
Writes only into outputs/ddr_recoverability/.

  selftest : CPU helper checks + GPU recomputation of frozen IDRiD E1 A64 jobs
             (lesion/control PSNR must match saved records within 1e-5)
  run      : full collection (requires passed selftest and matching plan hashes)
"""
import _pathfix
import argparse, hashlib, json, os, shutil, time, traceback, tempfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from skimage.metrics import structural_similarity
import train_aptos_image_only as train
from run_main_evaluation import sha, read, atomic_json, crop, errors, contrast, commit, complete
from src.diffusion.base_sampler import corrupt
from src.diffusion.ddpm import DDPMSampler
from src.diffusion.model_wrapper import NetworkDenoiser
from src.metrics.robust_contrast import local_ring

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/ddr_recoverability'
REV1 = ROOT / 'outputs/main_cohort'
MIN2 = ROOT / 'outputs/main_evaluation'
CKPT = REV1 / 'models/A64_best.pt'
MEMORY_FRACTION = 0.25
# Frozen IDRiD E1 A64 DDPM jobs recomputed by the self-test (one full-cap, one short multi-lesion).
SELFTEST_JOBS = ['7422a2050456e061ee5afb0d21e9c006e6075327870d80a302994e203b649ee1']


def local(path, folder):
    p = Path(path)
    return p if p.exists() else folder / p.name


def status(**data):
    atomic_json(OUT / 'execution_status.json', {'utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(), **data})


def setup_torch():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    train.set_global_seed(1234)
    return train.build_schedule('linear', num_timesteps=1000, beta_start=.0001, beta_end=.02)


def load_denoiser(expected_sha):
    assert sha(CKPT) == expected_sha, 'A64 checkpoint hash mismatch'
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    network = train.efficient(train.UNet(train.UNetConfig(**ck['unet_config']))).cuda().eval()
    network.load_state_dict(ck['model_state_dict'])
    del ck
    return NetworkDenoiser(network, expected_sha)


def load_image(image, lesions, input_folder):
    """Inputs for an E1 job: original float32 image and all recoverability-eligible lesions of the image."""
    with np.load(local(image['cache'], input_folder)) as z:
        reference = z['x'].copy(); fov = z['fov'].astype(bool); forbidden = z['forbidden'].astype(bool)
    contexts = []
    for l in lesions:
        if l['image_id'] == image['image_id'] and l['recoverability_eligible']:
            with np.load(local(l['mask_cache'], input_folder)) as z:
                mask = z['mask'].astype(bool)
            contexts.append((l, mask, local_ring(mask, 6)))
    assert reference.dtype == np.float32 and np.isfinite(reference).all()
    return reference, fov, forbidden, contexts


def reconstruct_and_measure(j, reference, fov, forbidden, contexts, denoiser, schedule):
    """Identical arithmetic to run_main_evaluation.run for an E1 DDPM job."""
    assert j['sampler'] == 'ddpm' and j['lesion_id'] is None and j['lambda'] == 1
    x = torch.from_numpy(reference.copy()).permute(2, 0, 1).unsqueeze(0).cuda()
    began = time.monotonic()
    sampler = DDPMSampler(schedule, denoiser)
    with torch.inference_mode():
        xt = corrupt(x, j['t'], schedule, seed=j['forward_seed']).x_t
        y = sampler.reverse(xt, j['t'], j['reverse_seed'], j['num_steps']).x_0_hat
        pred = y[0].permute(1, 2, 0).cpu().numpy().copy()
    del y, xt, sampler, x
    assert pred.dtype == np.float32 and np.isfinite(pred).all(), 'Nonfinite output'
    arrays = {}; measurements = []
    for l, mask, ring in contexts:
        lid = l['lesion_id']; b = l['roi_bbox']; cb = l['control_box']
        extended = binary_dilation(mask, iterations=8); rr, cc = np.where(extended)
        rb = [int(rr.min()), int(rr.max()+1), int(cc.min()), int(cc.max()+1)]
        arrays[lid+'_roi'] = crop(pred, b).copy(); arrays[lid+'_control'] = crop(pred, cb).copy(); arrays[lid+'_ring_context'] = crop(pred, rb).copy()
        cin = contrast(reference, mask, ring); cout = contrast(pred, mask, ring)
        rings = []
        for width in [4, 6, 8]:
            for exclude in [False, True]:
                rm = local_ring(mask, width) & fov
                if exclude: rm &= ~(forbidden & ~mask)
                enough = int(rm.sum()) >= 20
                rings.append({'width': width, 'exclude_other_GT': exclude, 'ring_pixels': int(rm.sum()), 'eligible_ring_size': enough,
                              'input_contrast': contrast(reference, mask, rm) if enough else None,
                              'output_contrast': contrast(pred, mask, rm) if enough else None})
        measurements.append({'lesion_id': lid, 'roi_bbox': b, 'control_box': cb, 'ring_context_box': rb,
            'lesion': errors(crop(pred, b), crop(reference, b)), 'control': errors(crop(pred, cb), crop(reference, cb)),
            'input_contrast': cin, 'output_contrast': cout, 'absolute_contrast_error': abs(cout-cin), 'ring_sensitivity': rings})
    whole = {'all_pixels': errors(pred, reference), 'fov': errors(pred[fov], reference[fov]),
             'ssim': float(structural_similarity(reference, pred, data_range=2, channel_axis=-1))}
    if j['forward_index'] == 0:
        arrays['full_rgb'] = pred
    metadata = {'input_float32_sha256': hashlib.sha256(reference.tobytes()).hexdigest(), 'metrics': measurements, 'whole_image': whole,
                'elapsed_seconds': time.monotonic()-began,
                'sampled_indices': torch.linspace(j['t'], 0, j['num_steps'], dtype=torch.long).tolist(), 'terminal_index': -1}
    return arrays, metadata


def selftest():

    # CPU helper checks (same semantics as the frozen runner's tests, written to our own folder).
    e = errors(np.ones((4, 4, 3)), np.zeros((4, 4, 3)))
    assert e['mse'] == 1 and abs(e['psnr']-10*np.log10(4)) < 1e-12
    assert errors(np.ones(3), np.ones(3))['psnr'] is None
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        folder = Path(td); job = {'job_id': 'toy'}
        assert not complete(folder, job)
        (folder/'toy.npz').write_bytes(b'partial'); assert not complete(folder, job)
        commit(folder, job, {'a': np.ones(3)}, {'metric': 1}); assert complete(folder, job)
        (folder/'toy.npz').write_bytes(b'corrupt')
        try: complete(folder, job)
        except AssertionError: pass
        else: raise AssertionError('Corruption was not detected')
    # GPU replication of frozen IDRiD E1 A64 jobs.
    schedule = setup_torch()
    cohort = read(REV1/'cohort_manifest.json')
    images = {i['image_id']: i for i in cohort['images']}
    frozen_jobs = {}
    for line in (MIN2/'jobs.jsonl').read_text().splitlines():
        j = json.loads(line)
        if j['first_block'] == 'E1' and j['model'] == 'A64' and j['sampler'] == 'ddpm': frozen_jobs[j['job_id']] = j
    # Add a short-t, higher forward index job from an image with several lesions to exercise seeds and lesion lists.
    multi = sorted({l['image_id'] for l in cohort['lesions'] if l['recoverability_eligible']},
                   key=lambda i: (-sum(1 for l in cohort['lesions'] if l['image_id'] == i and l['recoverability_eligible']), i))[0]
    short = [j for j in frozen_jobs.values() if j['image_id'] == multi and j['t'] == 77 and j['forward_index'] == 4]
    ids = SELFTEST_JOBS + [short[0]['job_id']]
    denoiser = load_denoiser(read(MIN2/'resolved_design.json')['checkpoint_sha256']['A64'])
    results = []; ok = True
    for jid in ids:
        j = frozen_jobs[jid]
        saved = read(MIN2/'records/E1/A64'/(jid+'.json'))
        assert saved['job'] == j
        ref, fov, forb, ctx = load_image(images[j['image_id']], cohort['lesions'], REV1/'inputs')
        _, meta = reconstruct_and_measure(j, ref, fov, forb, ctx, denoiser, schedule)
        assert meta['input_float32_sha256'] == saved['input_float32_sha256'], 'input hash differs'
        old = {m['lesion_id']: m for m in saved['metrics']}; new = {m['lesion_id']: m for m in meta['metrics']}
        assert set(old) == set(new), 'lesion set differs'
        diffs = []
        for lid in old:
            for region in ['lesion', 'control']:
                diffs.append(abs(old[lid][region]['psnr']-new[lid][region]['psnr']))
        dmax = max(diffs)
        whole = abs(saved['whole_image']['all_pixels']['psnr']-meta['whole_image']['all_pixels']['psnr'])
        passed = bool(dmax <= 1e-5)
        ok &= passed
        results.append(dict(job_id=jid, image_id=j['image_id'], t=j['t'], forward_index=j['forward_index'], lesions=len(old),
                            max_abs_psnr_diff=dmax, exact=bool(dmax == 0), whole_image_psnr_abs_diff=whole,
                            seconds=meta['elapsed_seconds'], passed=passed))
        print(json.dumps(results[-1]), flush=True)
    atomic_json(OUT/'runtime_selftest.json', dict(passed=bool(ok), tolerance=1e-5, memory_fraction=MEMORY_FRACTION,
        cpu_tests=['PSNR analytic', 'infinite PSNR marker', 'partial write resume', 'output hash corruption detection'],
        gpu_replication=results, runner_sha256=sha(__file__), utc=datetime.now(timezone.utc).isoformat()))
    assert ok, 'Self-test replication failed'
    print('SELFTEST PASSED', flush=True)


def verify():
    for path, h in read(OUT/'plan_hashes.json').items():
        assert sha(path) == h, f'Plan hash mismatch: {path}'
    st = read(OUT/'runtime_selftest.json')
    assert st['passed'] and st['runner_sha256'] == sha(__file__), 'Self-test missing or stale'
    cohort = read(OUT/'cohort.json')
    for im in cohort['images']: assert sha(im['cache']) == im['cache_sha256']
    for l in cohort['lesions']:
        if l['recoverability_eligible']: assert sha(l['mask_cache']) == l['mask_cache_sha256']
    return cohort


def run(limit):
    lock = OUT/'execution.lock'
    with lock.open('x') as f: f.write(str(os.getpid()))
    finished = 0; executed = 0; started = time.monotonic()
    try:
        status(state='verifying_inputs_and_models')
        cohort = verify(); design = read(OUT/'design.json')
        images = {i['image_id']: i for i in cohort['images']}
        jobs = [json.loads(line) for line in (OUT/'jobs.jsonl').read_text().splitlines()]
        jobs.sort(key=lambda j: (j['image_id'], j['t'], j['forward_index']))
        schedule = setup_torch(); denoiser = load_denoiser(design['checkpoint_sha256'])
        plan_sha = sha(OUT/'plan_hashes.json')
        current = None
        folder = OUT/'records'/'E1_DDR'/'A64'
        for j in jobs:
            if complete(folder, j): finished += 1; continue
            assert shutil.disk_usage(OUT).free >= 30*1024**3, 'Disk space below 30GiB'
            if current != j['image_id']:
                ref, fov, forb, ctx = load_image(images[j['image_id']], cohort['lesions'], OUT/'inputs')
                assert ctx, 'Image without eligible lesions'
                current = j['image_id']
            status(state='running', completed=finished, total=len(jobs), current_job=j['job_id'], image_id=j['image_id'], t=j['t'],
                   forward_index=j['forward_index'], session_executed=executed)
            arrays, meta = reconstruct_and_measure(j, ref, fov, forb, ctx, denoiser, schedule)
            meta['plan_hashes_sha256'] = plan_sha
            commit(folder, j, arrays, meta)
            finished += 1; executed += 1
            status(state='running', completed=finished, total=len(jobs), session_executed=executed,
                   session_seconds=time.monotonic()-started, last_job=j['job_id'], last_t=j['t'], last_seconds=meta['elapsed_seconds'])
            if executed % 10 == 0:
                print(json.dumps({'completed': finished, 'total': len(jobs), 'image_id': j['image_id'], 'session_seconds': time.monotonic()-started}), flush=True)
            if limit and executed >= limit:
                status(state='bounded_check_complete', completed=finished, total=len(jobs), session_executed=executed); return
        status(state='reconstructions_complete', completed=finished, total=len(jobs), analysis_state='pending')
    except Exception as exc:
        status(state='blocked', completed=finished, error=repr(exc), traceback=traceback.format_exc()); raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['selftest', 'run']); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    selftest() if a.mode == 'selftest' else run(a.limit)
