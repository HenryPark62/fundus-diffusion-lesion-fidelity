"""Native-input public-model experiment (LED under its own degradation model).

Modes
  selftest : CPU checks of the native degradation operator, CRN locality and
             resume/integrity logic (no model outputs).
  pilot    : logged pipeline/timing debug on IDRiD images WITHOUT soft exudates
             (outside the 40-image SE cohort); lambda = 1 only; excluded from
             every analysis.  Writes only to <OUT>/pilot/.
  run      : resumable execution of the frozen jobs.jsonl after verifying
             plan_hashes.json.  One JSON per job is the completion marker,
             written after its NPZ and the NPZ hash.

Never writes outside outputs/led_native.
"""
import _pathfix
import argparse, hashlib, json, os, shutil, time, traceback
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from skimage.metrics import structural_similarity
from run_main_evaluation import read, sha, atomic_json, complete, commit, contrast, crop, errors
from src.analysis.counterfactual import construct_counterfactual
from src.metrics.robust_contrast import local_ring
from src.analysis.native_degradation import study_region, sample_parameters, native_condition, SEVERITY_TYPES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/led_native'
SOURCE_COHORT = ROOT / 'outputs/main_cohort/cohort_manifest.json'
from src.utils import paths as paths_cfg  # noqa: E402
LED_REPO = paths_cfg.LED_REPO
LED_CKPT = paths_cfg.LED_CKPT
LAMBDAS = [0.5, 1.0, 1.5]
MEMORY_FRACTION = 0.35


def resolve(path):
    """Cohort caches store absolute paths; fall back to the same file under this repository's outputs/."""
    p = Path(path)
    if p.exists():
        return p
    parts = p.parts
    if 'outputs' in parts:
        alt = ROOT.joinpath(*parts[parts.index('outputs'):])
        if alt.exists():
            return alt
    raise FileNotFoundError(path)


def draw_seed(seed_index, draw_index):
    return 31_000_000 + int(seed_index) * 100 + int(draw_index)


def load_image(entry):
    with np.load(resolve(entry['cache'])) as z:
        return z['x'].copy(), z['fov'].astype(bool).copy()


def load_mask(lesion):
    with np.load(resolve(lesion['mask_cache'])) as z:
        return z['mask'].astype(bool)


def degradation_for(x1, fov, seed_index, draw_index):
    """Frozen per-(image, draw) operator: region and parameters from lambda=1."""
    region = study_region(x1, fov)
    params = sample_parameters((x1.astype(np.float64) + 1) / 2, region, draw_seed(seed_index, draw_index))
    return region, params


def range_audit(cond, region, fov):
    outside = np.abs(cond) > 1
    at_bound = np.abs(cond) >= 1 - 1e-7
    return dict(min=float(cond.min()), max=float(cond.max()),
                fraction_outside_native_range_all=float(outside.mean()),
                fraction_outside_native_range_fov=float(outside[fov].mean()),
                fraction_at_bound_fov=float(at_bound[fov].mean()),
                fraction_region_pixels=float(region.mean()))


def build_led():
    from src.analysis.diffusion_baselines import LED
    return LED(LED_REPO, LED_CKPT, 'cuda')


def led_forward(model, cond, seed):
    """cond: HWC float32 in [-1,1] (LED native).  Returns HWC float32 in [-1,1]."""
    c = torch.from_numpy(np.ascontiguousarray(cond.transpose(2, 0, 1))).unsqueeze(0).cuda()
    with torch.inference_mode():
        y = model.sample_native(c, int(seed))  # author loop: add_noise to t=800, DDIM50 restricted to t<=800, eta=0
    pred = (y[0].permute(1, 2, 0).float().cpu().numpy() * 2 - 1).astype(np.float32)
    return pred


def whole_image(pred, cond, clean, fov):
    return dict(output_fov=errors(pred[fov], clean[fov]), input_fov=errors(cond[fov], clean[fov]),
                output_ssim=float(structural_similarity(clean, pred, data_range=2, channel_axis=-1)),
                input_ssim=float(structural_similarity(clean, cond, data_range=2, channel_axis=-1)))


# --------------------------------------------------------------------------- selftest
def selftest():
    import tempfile
    cohort = read(SOURCE_COHORT)
    ims = {i['image_id']: i for i in cohort['images']}
    ls = {l['lesion_id']: l for l in cohort['lesions']}
    lid = cohort['sentinel_official_test_one_per_image'][0]
    lesion = ls[lid]
    x1, fov = load_image(ims[lesion['image_id']])
    mask = load_mask(lesion)
    region, params = degradation_for(x1, fov, ims[lesion['image_id']]['seed_index'], 0)
    region2, params2 = degradation_for(x1, fov, ims[lesion['image_id']]['seed_index'], 0)
    assert params == params2 and np.array_equal(region, region2), 'Parameter sampling not deterministic'
    checks = []
    for s in range(4):
        base = native_condition(x1, region, params, s)
        assert base.dtype == np.float32 and np.isfinite(base).all()
        assert base.min() >= -1 and base.max() <= 1, 'Native range violated'
        assert np.array_equal(base, native_condition(x1, region, params, s)), 'Operator not deterministic'
        blur_reach = max(params['blur']['rad_w'], params['blur']['rad_h']) // 2 if s >= 1 else 0
        outside = ~binary_dilation(mask, iterations=4 + blur_reach + 1)
        for lam in [0.5, 1.5]:
            xl, _ = construct_counterfactual(x1, mask, lam, ring_dilation_px=6, blend_width_px=2)
            cl = native_condition(xl, region, params, s)
            err = float(np.max(np.abs(cl[outside] - base[outside])))
            assert err == 0.0, f'CRN locality failed s={s} lam={lam} err={err}'
            checks.append(dict(severity=s, lam=lam, max_outside_change=err))
    s0 = native_condition(x1, region, None, 0)
    ring = local_ring(mask, 6)
    assert abs(contrast(s0, mask, ring) - contrast(x1, mask, ring)) < 1e-6, 's0 changes lesion contrast'
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        folder = Path(td); job = {'job_id': 'toy'}
        assert not complete(folder, job)
        (folder / 'toy.npz').write_bytes(b'partial')
        assert not complete(folder, job)
        commit(folder, job, {'a': np.ones(3)}, {'m': 1})
        assert complete(folder, job)
        (folder / 'toy.npz').write_bytes(b'corrupt')
        try:
            complete(folder, job)
        except AssertionError:
            pass
        else:
            raise AssertionError('Corruption not detected')
    atomic_json(OUT / 'runtime_selftest.json', dict(passed=True, utc=datetime.now(timezone.utc).isoformat(),
                tests=['deterministic parameter sampling', 'deterministic operator', 'native range [-1,1] at s0-s3',
                       'CRN locality: lambda changes cond only within lesion dilation + blur reach (exact zero elsewhere)',
                       's0 preserves lesion contrast', 'partial-write resume', 'output hash corruption detection'],
                locality_checks=checks, lesion=lid))
    print('selftest passed', flush=True)


# --------------------------------------------------------------------------- pilot
def pilot(images, seeds):
    """Debug/timing on non-SE IDRiD images; lambda=1; excluded from analysis."""
    P = OUT / 'pilot'; P.mkdir(parents=True, exist_ok=True)
    log = P / 'pilot_log.jsonl'
    torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    cohort = read(SOURCE_COHORT); ims = {i['image_id']: i for i in cohort['images']}
    se_images = {l['image_id'] for l in cohort['lesions']}
    model = build_led()
    entry = dict(utc=datetime.now(timezone.utc).isoformat(), event='pilot_start', images=images, seeds=seeds,
                 note='Pipeline/timing debug only; images have no soft-exudate annotation; excluded from all analyses')
    with log.open('a', encoding='utf-8') as f: f.write(json.dumps(entry) + '\n')
    # Parity against the author's LEDPipeline on one native input.
    parity = None
    try:
        import sys, types
        from diffusers import DDPMScheduler
        if 'bunch' not in sys.modules:  # only used by optional backends (backend=None here)
            stub = types.ModuleType('bunch'); stub.Bunch = dict; sys.modules['bunch'] = stub
        sys.path.insert(0, str(LED_REPO))
        prev = Path.cwd(); os.chdir(LED_REPO)
        try:
            from led.pipelines.led_pipeline import LEDPipeline
        finally:
            os.chdir(prev)
        pipe = LEDPipeline(unet=model.net, scheduler=DDPMScheduler(num_train_timesteps=1000, beta_schedule='linear', prediction_type='epsilon'))
        x1, fov = load_image(ims[images[0]])
        region, params = degradation_for(x1, fov, ims[images[0]]['seed_index'], 0)
        cond = native_condition(x1, region, params, 3)
        u = torch.from_numpy(((cond + 1) / 2).transpose(2, 0, 1)).unsqueeze(0).cuda()
        ref = pipe(u, generator=torch.Generator(device='cpu').manual_seed(20000000), output_type='numpy', output_max_val=1)
        ours = (led_forward(model, cond, 20000000) + 1) / 2
        parity = dict(max_abs_difference=float(np.max(np.abs(ref[0] - ours))), input='LEDPipeline tensor path on [0,1] input')
    except Exception as exc:
        parity = dict(error=repr(exc))
    with log.open('a', encoding='utf-8') as f: f.write(json.dumps(dict(event='author_pipeline_parity', **parity)) + '\n')
    for iid in images:
        assert iid not in se_images, 'Pilot must not use SE cohort images'
        x1, fov = load_image(ims[iid])
        region, params = degradation_for(x1, fov, ims[iid]['seed_index'], 0)
        for s in range(4):
            cond = native_condition(x1, region, params if s else None, s)
            for seed in seeds:
                t0 = time.monotonic(); torch.cuda.synchronize()
                pred = led_forward(model, cond, 20000000 + seed)
                torch.cuda.synchronize(); el = time.monotonic() - t0
                w = whole_image(pred, cond, x1, fov)
                rec = dict(event='pilot_job', image_id=iid, severity=s, de_type=SEVERITY_TYPES[s], seed=20000000 + seed,
                           seconds=el, max_memory_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                           input_range=range_audit(cond, region, fov), finite=bool(np.isfinite(pred).all()),
                           output_fov_psnr=w['output_fov']['psnr'], input_fov_psnr=w['input_fov']['psnr'],
                           output_ssim=w['output_ssim'], input_ssim=w['input_ssim'])
                with log.open('a', encoding='utf-8') as f: f.write(json.dumps(rec) + '\n')
                print(json.dumps(rec), flush=True)
                if seed == seeds[0]:
                    np.savez_compressed(P / f'{iid}_s{s}.npz', cond=cond.astype(np.float16), pred=pred.astype(np.float16))


# --------------------------------------------------------------------------- run
def status(**kw):
    atomic_json(OUT / 'execution_status.json', dict(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), **kw))


def verify_plan():
    for p, h in read(OUT / 'plan_hashes.json').items():
        assert sha(p) == h, f'Plan hash mismatch: {p}'
    assert read(OUT / 'runtime_selftest.json')['passed']


def run(limit):
    lock = OUT / 'execution.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    finished = 0; executed = 0; start = time.monotonic()
    try:
        status(state='verifying')
        verify_plan()
        cohort = read(OUT / 'cohort.json')
        ims = {i['image_id']: i for i in cohort['images']}
        ls = {l['lesion_id']: l for l in cohort['lesions']}
        dparams = read(OUT / 'degradation_params.json')
        input_hashes = read(OUT / 'inputs_manifest.json')
        design = read(OUT / 'design.json')
        jobs = [json.loads(s) for s in (OUT / 'jobs.jsonl').read_text(encoding='utf-8').splitlines()]
        order = design['block_order']
        jobs.sort(key=lambda j: (order.index(j['block']), j['image_id'], j['severity'], j['draw_index'], j['lambda'], j['native_index']))
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
        model = build_led()
        key = None; ctx = None
        for j in jobs:
            folder = OUT / 'records' / j['block']
            if complete(folder, j):
                finished += 1; continue
            assert shutil.disk_usage(OUT).free > 30 * 1024**3, 'Free disk below 30 GiB'
            k = (j['image_id'], j['lesion_id'], j['lambda'], j['severity'], j['draw_index'])
            if k != key:
                im = ims[j['image_id']]
                assert sha(resolve(im['cache'])) == im['cache_sha256']
                x1, fov = load_image(im)
                lesion = ls[j['lesion_id']]
                mask = load_mask(lesion); ring = local_ring(mask, 6)
                xl = x1
                if j['lambda'] != 1.0:
                    xl, _ = construct_counterfactual(x1, mask, j['lambda'], ring_dilation_px=6, blend_width_px=2)
                cin = contrast(xl, mask, ring)
                assert abs(cin - lesion['achieved_contrasts'][LAMBDAS.index(j['lambda'])]) < 1e-6, 'Input contrast QC mismatch'
                region, _ = degradation_for(x1, fov, im['seed_index'], j['draw_index'])
                params = dparams[j['image_id']][str(j['draw_index'])] if j['severity'] else None
                cond = native_condition(xl, region, params, j['severity'])
                input_sha = hashlib.sha256(cond.tobytes()).hexdigest()
                assert input_sha == input_hashes[j['input_key']], 'Native input hash mismatch'
                others = []
                if j['lambda'] == 1.0:
                    for l in [l for l in ls.values() if l['image_id'] == j['image_id'] and l['recoverability_eligible']]:
                        m = load_mask(l); others.append((l, m))
                ctx = dict(xl=xl, x1=x1, fov=fov, mask=mask, ring=ring, cond=cond, region=region, cin=cin,
                           input_sha=input_sha, others=others, audit=range_audit(cond, region, fov),
                           native_input_contrast=contrast(cond, mask, ring))
                key = k
            status(state='running', completed=finished, total=len(jobs), block=j['block'], current_job=j['job_id'], session_executed=executed)
            began = time.monotonic()
            pred = led_forward(model, ctx['cond'], j['native_seed'])
            elapsed = time.monotonic() - began
            assert pred.dtype == np.float32 and pred.shape == ctx['xl'].shape and np.isfinite(pred).all(), 'Invalid output'
            lesion = ls[j['lesion_id']]; b = lesion['roi_bbox']; cb = lesion['control_box']
            rr, cc = np.where(binary_dilation(ctx['mask'], iterations=8))
            rb = [int(rr.min()), int(rr.max() + 1), int(cc.min()), int(cc.max() + 1)]
            arrays = {'roi': crop(pred, b), 'control': crop(pred, cb), 'ring_context': crop(pred, rb)}
            primary = dict(lesion_id=j['lesion_id'], roi_bbox=b, control_box=cb, ring_context_box=rb,
                           input_contrast=ctx['cin'], native_input_contrast=ctx['native_input_contrast'],
                           output_contrast=contrast(pred, ctx['mask'], ctx['ring']),
                           lesion=errors(crop(pred, b), crop(ctx['xl'], b)), control=errors(crop(pred, cb), crop(ctx['xl'], cb)),
                           input_lesion=errors(crop(ctx['cond'], b), crop(ctx['xl'], b)),
                           input_control=errors(crop(ctx['cond'], cb), crop(ctx['xl'], cb)))
            recoverability = None; whole = None
            if j['lambda'] == 1.0:
                recoverability = []
                for l, m in ctx['others']:
                    lb, lc = l['roi_bbox'], l['control_box']
                    recoverability.append(dict(lesion_id=l['lesion_id'], lesion=errors(crop(pred, lb), crop(ctx['x1'], lb)),
                                               control=errors(crop(pred, lc), crop(ctx['x1'], lc)),
                                               input_lesion=errors(crop(ctx['cond'], lb), crop(ctx['x1'], lb)),
                                               input_control=errors(crop(ctx['cond'], lc), crop(ctx['x1'], lc))))
                whole = whole_image(pred, ctx['cond'], ctx['x1'], ctx['fov'])
                if j['native_index'] == 0:
                    arrays['full_rgb'] = pred
                    arrays['native_input_f16'] = ctx['cond'].astype(np.float16)
            commit(folder, j, arrays, dict(primary=primary, recoverability=recoverability, whole_image=whole,
                                           input_range=ctx['audit'], native_input_sha256=ctx['input_sha'],
                                           elapsed_seconds=elapsed, plan_hashes_sha256=sha(OUT / 'plan_hashes.json'),
                                           sampling='LED native: condition noised to t=800, DDIM50 restricted to t<=800 (41 NFE), eta=0, fp32, batch1'))
            finished += 1; executed += 1
            status(state='running', completed=finished, total=len(jobs), block=j['block'], session_executed=executed,
                   session_seconds=time.monotonic() - start, last_job_seconds=elapsed)
            if executed % 20 == 0:
                print(json.dumps(dict(completed=finished, total=len(jobs), block=j['block'],
                                      session_seconds_per_job=(time.monotonic() - start) / executed)), flush=True)
            if limit and executed >= limit:
                status(state='bounded_check_complete', completed=finished, total=len(jobs)); return
        status(state='reconstructions_complete', completed=finished, total=len(jobs), analysis_state='pending')
    except Exception as exc:
        status(state='failed', completed=finished, error=repr(exc), traceback=traceback.format_exc()); raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['selftest', 'pilot', 'run'])
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--images', nargs='*', default=['IDRiD_01', 'IDRiD_02'])
    p.add_argument('--seeds', nargs='*', type=int, default=[0, 1])
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.mode == 'selftest': selftest()
    elif a.mode == 'pilot': pilot(a.images, a.seeds)
    else: run(a.limit)
