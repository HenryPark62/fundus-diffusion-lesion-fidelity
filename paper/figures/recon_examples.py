"""Recompute the A64 jobs of one lesion (default IDRiD_59_L04) for Figs. 1, 2 and 4 and check them
against the saved records of scripts/run_main_evaluation.py.

Requires a CUDA GPU, the frozen main-collection folders and the A64 checkpoint. Run from the repository root:
    python paper/figures/recon_examples.py [LESION_ID]
Writes recon_examples.npz and recon_check.json to FIGURE_DIR (contains image data; do not redistribute).
"""
import sys, json, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
import _pathfix  # noqa: F401
import numpy as np
import torch
from scipy.ndimage import binary_dilation
import train_aptos_image_only as train
from src.diffusion.base_sampler import corrupt
from src.diffusion.ddpm import DDPMSampler
from src.diffusion.ddim import DDIMSampler
from src.diffusion.model_wrapper import NetworkDenoiser
from src.analysis.counterfactual import construct_counterfactual
from src.metrics.robust_contrast import local_ring
from src.utils.paths import FIGURE_DIR

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/main_evaluation'
OLD = ROOT / 'outputs/main_cohort'
LESION = sys.argv[1] if len(sys.argv) > 1 else 'IDRiD_59_L04'
MODEL = 'A64'
PUBLISHED_A64_SHA256 = '76aa8e3c4d85128961bbe6303c837b9379ddcb2b62d96c77c57cb2f4cf2b8555'  # A64 checkpoint of the paper


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def crop(x, b): return x[b[0]:b[1], b[2]:b[3]]
def contrast(x, mask, ring): return float(np.median(x[mask]) - np.median(x[ring]))


def wanted(j):
    if j['model'] != MODEL or j['lesion_id'] != LESION or j['forward_index'] != 0:
        return False
    cap = min(j['t'] + 1, 100)
    if j['num_steps'] != cap:
        return False
    if j['lambda'] == 1 and j['t'] in (77, 318, 700):
        if j['sampler'] == 'ddpm' and j['reverse_seed'] in (20000000, 20000001):
            return True
        if j['sampler'] == 'ddim' and j['eta'] == 0:
            return True
    if j['lambda'] in (0.5, 1.5) and j['t'] == 318 and j['sampler'] == 'ddim' and j['eta'] == 0:
        return True
    return False


def main():
    # integrity checks (same as runner.verify, restricted to what we use)
    for path, h in read(OUT / 'runtime_lock.json').items():
        assert sha(path) == h, f'Runtime hash mismatch: {path}'
    frozen = {r['model']: r for r in read(OLD / 'frozen_models.json')}
    ck_path = frozen[MODEL]['path']
    ck_sha = sha(ck_path)
    assert ck_sha == frozen[MODEL]['sha256'], ck_sha
    if ck_sha != PUBLISHED_A64_SHA256:
        print('note: A64 checkpoint differs from the published one', flush=True)
    cohort = read(OLD / 'cohort_manifest.json')
    images = {i['image_id']: i for i in cohort['images']}
    lesions = {l['lesion_id']: l for l in cohort['lesions']}
    les = lesions[LESION]
    im = images[les['image_id']]
    assert sha(im['cache']) == im['cache_sha256'] and sha(les['mask_cache']) == les['mask_cache_sha256']

    jobs = [json.loads(line) for line in (OUT / 'jobs.jsonl').read_text().splitlines()]
    jobs = [j for j in jobs if wanted(j)]
    blocks = list(read(OUT / 'volume.json')['blocks'])
    jobs.sort(key=lambda j: (blocks.index(j['first_block']), j['model'], j['image_id'], j['lesion_id'] or '', j['lambda'], j['t'], j['forward_index'], j['sampler'], j['eta'] or 0, j['reverse_seed'], j['num_steps']))
    print(len(jobs), 'jobs', flush=True)

    # identical runtime setup to run_main_evaluation.run()
    torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(.65); train.set_global_seed(1234)
    schedule = train.build_schedule('linear', num_timesteps=1000, beta_start=.0001, beta_end=.02)
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    network = train.efficient(train.UNet(train.UNetConfig(**ck['unet_config']))).cuda().eval()
    network.load_state_dict(ck['model_state_dict']); del ck
    nparams = sum(p.numel() for p in network.parameters())
    denoiser = NetworkDenoiser(network, ck_sha)
    abar = schedule.alphas_cumprod().double().numpy()

    with np.load(im['cache']) as z:
        original = z['x'].copy(); fov = z['fov'].astype(bool)
    with np.load(les['mask_cache']) as z:
        mask = z['mask'].astype(bool)
    ring = local_ring(mask, 6)

    saved_arrays = {'original': original, 'fov': fov, 'mask': mask}
    refs = {}
    report = []
    max_pix = 0.0; max_con = 0.0
    for j in jobs:
        lam = j['lambda']
        if lam not in refs:
            reference, _ = construct_counterfactual(original, mask, lam, ring_dilation_px=6, blend_width_px=2)
            ci = contrast(reference, mask, ring)
            assert abs(ci - les['achieved_contrasts'][[.5, 1, 1.5].index(lam)]) < 1e-6
            assert reference.dtype == np.float32
            refs[lam] = reference
            saved_arrays[f'ref_lam{lam}'] = reference
        reference = refs[lam]
        x = torch.from_numpy(reference.copy()).permute(2, 0, 1).unsqueeze(0).cuda()
        sampler = DDPMSampler(schedule, denoiser) if j['sampler'] == 'ddpm' else DDIMSampler(schedule, denoiser, eta=j['eta'])
        with torch.inference_mode():
            xt = corrupt(x, j['t'], schedule, seed=j['forward_seed']).x_t
            y = sampler.reverse(xt, j['t'], j['reverse_seed'], j['num_steps']).x_0_hat
            pred = y[0].permute(1, 2, 0).cpu().numpy().copy()
            xt_np = xt[0].permute(1, 2, 0).cpu().numpy().copy()
        assert pred.dtype == np.float32 and np.isfinite(pred).all()

        rec = read(OUT / 'records' / j['first_block'] / j['model'] / (j['job_id'] + '.json'))
        assert rec['job'] == j
        input_sha = hashlib.sha256(reference.tobytes()).hexdigest()
        m = [mm for mm in rec['metrics'] if mm['lesion_id'] == LESION][0]
        b = m['roi_bbox']; cb = m['control_box']; rb = m['ring_context_box']
        extended = binary_dilation(mask, iterations=8); rr, cc = np.where(extended)
        assert rb == [int(rr.min()), int(rr.max() + 1), int(cc.min()), int(cc.max() + 1)]
        npz_path = OUT / 'records' / j['first_block'] / j['model'] / (j['job_id'] + '.npz')
        assert sha(npz_path) == rec['output_sha256']
        with np.load(npz_path) as z:
            diffs = {k: float(np.abs(z[LESION + suffix].astype(np.float64) - crop(pred, box).astype(np.float64)).max())
                     for k, suffix, box in [('roi', '_roi', b), ('control', '_control', cb), ('ring_context', '_ring_context', rb)]}
        cout = contrast(pred, mask, ring)
        dcon = abs(cout - m['output_contrast'])
        dpix = max(diffs.values())
        max_pix = max(max_pix, dpix); max_con = max(max_con, dcon)
        key = f"{j['sampler']}_eta{j['eta']}_t{j['t']}_lam{lam}_rs{j['reverse_seed']}"
        saved_arrays['pred_' + key] = pred
        saved_arrays[f'xt_t{j["t"]}_lam{lam}'] = xt_np
        row = {'key': key, 'job_id': j['job_id'], 'block': j['first_block'], 'num_steps': j['num_steps'],
               'forward_seed': j['forward_seed'], 'reverse_seed': j['reverse_seed'],
               'input_sha_match': input_sha == rec['input_float32_sha256'],
               'saved_output_contrast': m['output_contrast'], 'reproduced_output_contrast': cout,
               'abs_contrast_diff': dcon, 'max_abs_pixel_diff': diffs}
        report.append(row)
        print(json.dumps(row), flush=True)
        del y, xt, sampler

    summary = {'lesion_id': LESION, 'image_id': les['image_id'], 'official_split': im['official_split'],
               'checkpoint_sha256': ck_sha, 'parameters': nparams,
               'abar': {str(t): abar[t] for t in (77, 318, 700)},
               'noise_sd': {str(t): float(np.sqrt(1 - abar[t]) / np.sqrt(abar[t])) for t in (77, 318, 700)},
               'max_abs_output_contrast_diff': max_con, 'max_abs_roi_pixel_diff': max_pix, 'jobs': report}
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    (FIGURE_DIR / 'recon_check.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    np.savez_compressed(FIGURE_DIR / 'recon_examples.npz', **saved_arrays)
    print('MAX contrast diff', max_con, 'MAX pixel diff', max_pix)


if __name__ == '__main__':
    main()
