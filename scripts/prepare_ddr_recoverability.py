"""DDR A64 recoverability (E1 mirror): input-only cohort audit and frozen plan.

No model inference and no reconstruction outcome is consulted. Frozen folders
(main_cohort, main_evaluation, led_stress_ddr_contrast)
are only read. All outputs go to outputs/ddr_recoverability/.
"""
import _pathfix
import hashlib, io, json, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from inventory_ddr_archive import SplitReader
from run_main_evaluation import sha, read, atomic_json
from src.data.preprocessing import PreprocessingConfig, preprocess_image, apply_mask_geometry
from src.analysis.lesion_roi import extract_lesion_components, compute_fov_validity_mask, sample_control_roi
from src.metrics.robust_contrast import local_ring
from src.utils import paths as paths_cfg

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/ddr_recoverability'
REV1 = ROOT / 'outputs/main_cohort'
MIN2 = ROOT / 'outputs/main_evaluation'
RR = ROOT / 'outputs/led_stress_ddr_contrast'
ARCHIVE = paths_cfg.DDR_ARCHIVE_DIR
PREFIX = 'DDR-dataset/lesion_segmentation/test/'
N_FORWARD = 5
BOOT_SEED = 20261023
BOOT_B = 20000


def local(path, folder):
    """Manifests store absolute paths; fall back to the same file name inside this repository's outputs/."""
    p = Path(path)
    return p if p.exists() else folder / p.name


def audit_cohort():
    """Rebuild DDR SE components from the official archive and apply the IDRiD E1 eligibility rule."""
    source = read(RR / 'cohort.json')
    images = [dict(i) for i in source['images'] if i['image_id'].startswith('DDR_')]
    lesions = [dict(l) for l in source['lesions'] if l['image_id'].startswith('DDR_')]
    assert len(images) == 42, len(images)
    config = PreprocessingConfig()
    parts = sorted(ARCHIVE.glob('DDR-dataset.zip.*'))
    assert len(parts) == 10, parts
    checks = []
    (OUT / 'inputs').mkdir(parents=True, exist_ok=True)
    by_image = {}
    for l in lesions:
        by_image.setdefault(l['image_id'], []).append(l)
    with zipfile.ZipFile(SplitReader(parts)) as z:
        for im in images:
            iid = im['image_id']
            im['cache'] = str(local(im['cache'], RR / 'inputs').resolve())
            assert sha(im['cache']) == im['cache_sha256'], ('cache hash', iid)
            data = z.read(im['source_member'])
            assert hashlib.sha256(data).hexdigest() == im['source_sha256'], ('source hash', iid)
            raw = np.array(Image.open(io.BytesIO(data)).convert('RGB'))
            x, geom = preprocess_image(raw, config)
            fov = compute_fov_validity_mask(raw, geom)
            forbidden = np.zeros(x.shape[:2], bool)
            masks = {}
            for lt, prov in im['mask_sources'].items():
                b = z.read(prov['member'])
                assert hashlib.sha256(b).hexdigest() == prov['sha256'], ('mask hash', iid, lt)
                m = np.array(Image.open(io.BytesIO(b)))
                if m.ndim == 3:
                    m = np.any(m > 0, axis=-1)
                masks[lt] = m
                forbidden |= apply_mask_geometry(m, geom).astype(bool)
            with np.load(im['cache']) as c:
                cx, cfov, cforb = c['x'], c['fov'].astype(bool), c['forbidden'].astype(bool)
            assert np.array_equal(cx, x.astype(np.float32)) and np.array_equal(cfov, fov) and np.array_equal(cforb, forbidden), ('cache mismatch', iid)
            components, _ = extract_lesion_components(iid, masks['SE'], raw, config, roi_padding=6)
            frozen = {l['lesion_id']: l for l in by_image.get(iid, [])}
            assert set(frozen) == {c.lesion_id for c in components}, ('component set', iid)
            for c in components:
                l = frozen[c.lesion_id]
                assert l['original_label'] == c.original_label and l['processed_area_px'] == (c.processed_area_px or 0)
                row = dict(lesion_id=c.lesion_id, excluded=bool(c.excluded), frozen_reason=l['reason'])
                if not c.excluded:
                    mask = c.processed_mask
                    ring = local_ring(mask, 6)
                    box = c.roi_bbox
                    control = sample_control_roi((box[1]-box[0], box[3]-box[2]), x, forbidden, fov, float(x[ring].mean()),
                                                 rng=np.random.default_rng(5000000 + im['seed_index']*100000 + c.original_label))
                    assert list(box) == l['roi_bbox'], ('roi bbox', c.lesion_id)
                    assert (list(control) if control else None) == l['control_box'], ('control box', c.lesion_id)
                    # Same rule as prepare_cohort.py (IDRiD E1 cohort).
                    idrid_rule = bool((c.processed_area_px or 0) >= 5 and control is not None)
                    l['contrast_rule_recoverability_flag'] = bool(l['recoverability_eligible'])
                    l['recoverability_eligible'] = idrid_rule
                    row.update(idrid_rule=idrid_rule, contrast_rule_flag=l['contrast_rule_recoverability_flag'])
                    if idrid_rule:
                        if 'mask_cache' in l:
                            l['mask_cache'] = str(local(l['mask_cache'], RR / 'inputs').resolve())
                            assert sha(l['mask_cache']) == l['mask_cache_sha256'], ('mask cache hash', c.lesion_id)
                            with np.load(l['mask_cache']) as mz:
                                assert np.array_equal(mz['mask'].astype(bool), mask.astype(bool)), ('mask mismatch', c.lesion_id)
                            row['mask_source'] = 'led_stress_ddr_contrast (verified identical)'
                        else:
                            p = OUT / 'inputs' / f'{c.lesion_id}_mask.npz'
                            np.savez_compressed(p, mask=mask)
                            l.update(mask_cache=str(p.resolve()), mask_cache_sha256=sha(p), mask_cache_origin='regenerated (IDRiD-rule eligible, not cached by the DDR contrast experiment)')
                            row['mask_source'] = 'regenerated'
                else:
                    l['contrast_rule_recoverability_flag'] = bool(l['recoverability_eligible'])
                    l['recoverability_eligible'] = False
                checks.append(row)
            im['fov_pixels'] = int(fov.sum())
            print(json.dumps(dict(audited=iid, lesions=len(components))), flush=True)
    return images, lesions, checks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'plan_hashes.json').exists(), 'Frozen plan already exists; amend explicitly'
    images, lesions, checks = audit_cohort()
    eligible = [l for l in lesions if l['recoverability_eligible']]
    positive = sorted({l['image_id'] for l in eligible})
    strict = [l for l in eligible if l['contrast_rule_recoverability_flag']]
    summary = dict(images=len(images), se_components=len(lesions),
                   reasons=dict(Counter(l['reason'] for l in lesions)),
                   idrid_rule_eligible_lesions=len(eligible), idrid_rule_eligible_images=len(positive),
                   contrast_rule_flag_lesions=len(strict),
                   contrast_rule_flag_images=len({l['image_id'] for l in strict}),
                   added_by_idrid_rule=[l['lesion_id'] for l in eligible if not l['contrast_rule_recoverability_flag']])
    assert len(positive) == 42
    atomic_json(OUT / 'cohort.json', dict(images=images, lesions=lesions,
        source=str((RR / 'cohort.json').resolve()), source_sha256=sha(RR / 'cohort.json'),
        eligibility_rule='recoverability_eligible = processed_area_px>=5 and control_box is not None (prepare_cohort.py, IDRiD E1)',
        uses='input images, official masks and input-only QC; no model outputs'))
    atomic_json(OUT / 'cohort_audit.json', dict(summary=summary, per_lesion=checks,
        verified=['archive source and mask sha256', 'cached float32 input/fov/forbidden bitwise equal to re-preprocessing',
                  'SE component set, labels and processed areas equal to the DDR contrast-experiment cohort',
                  'roi_bbox and control_box reproduce exactly with seed 5000000+seed_index*100000+label',
                  'cached masks bitwise equal to regenerated processed masks']))
    e1 = read(MIN2 / 'resolved_design.json')
    grid = e1['t_grid']
    frozen = {m['model']: m for m in read(REV1 / 'frozen_models.json')}
    ckpt = REV1 / 'models/A64_best.pt'
    assert sha(ckpt) == frozen['A64']['sha256']
    imgs = {i['image_id']: i for i in images}
    jobs = {}

    def add(image_id, t, f):
        r = 0 if t == 0 else f   # t0: no reverse noise; identical to planner rule
        steps = min(t + 1, 100)
        forward = 1000000 + imgs[image_id]['seed_index']*100000 + t*100 + f
        key = ('A64', image_id, None, 1, t, forward, 'ddpm', None, r, steps)
        jobs[key] = {'model': 'A64', 'checkpoint_sha256': frozen['A64']['sha256'], 'image_id': image_id,
                     'lesion_id': None, 'lambda': 1, 't': t, 'forward_index': f, 'forward_seed': forward,
                     'reverse_seed': 20000000 + r, 'sampler': 'ddpm', 'eta': None, 'num_steps': steps,
                     'precision': 'float32', 'first_block': 'E1_DDR', 'used_by': ['E1_DDR']}
    for iid in positive:
        for t in grid:
            for f in range(N_FORWARD):
                add(iid, t, f)
    rows = []
    for key, j in jobs.items():
        j['job_id'] = hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest()
        rows.append(j)
    assert len(rows) == 42 * 14 * 5 and len({r['job_id'] for r in rows}) == len(rows)
    seeds = [r['forward_seed'] for r in rows]
    assert len(set(seeds)) == len(seeds)
    nfe = sum(r['num_steps'] for r in rows)
    with (OUT / 'jobs.jsonl').open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True, separators=(',', ':')) + '\n')
    design = {
        'version': 'ddr_recoverability_v1', 'created_utc_date': '2026-11-11',
        'purpose': 'External replication of the A64 primary recoverability endpoint (E1, AUC_Delta) on DDR',
        'mirrors': {'design': str((MIN2 / 'resolved_design.json').resolve()), 'design_sha256': sha(MIN2 / 'resolved_design.json'),
                    'planner': 'scripts/plan_main_evaluation.py', 'runner': 'scripts/run_main_evaluation.py',
                    'summary': 'scripts/summarize_recoverability.py',
                    'idrid_result_not_used_for_decisions': 'A64 IDRiD 0.0368 is reported side-by-side only'},
        'model': 'A64', 'checkpoint': str(ckpt.resolve()), 'checkpoint_sha256': frozen['A64']['sha256'],
        'dataset': 'DDR official lesion_segmentation/test, SE-positive images (42), input-qualified in led_stress_ddr_contrast',
        'cohort': {'images': positive, 'n_images': len(positive), 'n_lesions': len(eligible),
                   'lesions': sorted(l['lesion_id'] for l in eligible),
                   'eligibility': 'all recoverability-eligible SE components per image; IDRiD rule: processed area>=5 px and a matched control box exists',
                   'control_boxes': 'reused from led_stress_ddr_contrast; reproduced exactly by sample_control_roi with rng 5000000+seed_index*100000+original_label (same algorithm as IDRiD)',
                   'exclusions': {'vanished_after_resize': [l['lesion_id'] for l in lesions if l['reason'] == 'vanished_after_resize'],
                                  'not_idrid_rule_eligible': [l['lesion_id'] for l in lesions if not l['recoverability_eligible']],
                                  'images': 'none (all 42 SE-positive official test images have >=1 eligible lesion; no APTOS overlap)'},
                   'idrid_rule_vs_contrast_rule_flag': summary},
        't_grid': grid, 'forward_draws': N_FORWARD,
        'seed_rules': {'forward': '1000000 + seed_index*100000 + t*100 + forward_index (seed_index 100..141 from the DDR contrast-experiment cohort)',
                       'reverse': '20000000 + forward_index; t0 uses reverse index 0', 'model_init_seed': 1234},
        'sampler': 'DDPM (linear beta 1e-4..2e-2, 1000 steps), num_steps=min(t+1,100)', 'precision': 'float32', 'batch': 1,
        'gpu_memory_fraction': 0.25, 'gpu_memory_fraction_note': 'shared GPU; frozen run used 0.65; does not change arithmetic (self-test checks)',
        'ddim_jobs': {'included': False,
                      'reason': 'In the frozen plan E1 also ran DDIM eta0 with forward0 only, which fed whole-image sampler quality summaries. '
                                'The primary AUC_Delta endpoint (primary_family.endpoints[0] = DDPM recoverability AUC) uses only the 5-forward DDPM jobs.'},
        'measurements': 'per job and eligible lesion: PSNR=10log10(4/MSE) on roi_bbox (lesion) and control_box (control) vs float32 input; contrast/ring and whole-image metrics stored as in the frozen runner; full_rgb saved for forward 0',
        'endpoint': {'name': 'AUC_Delta (DDR, A64, DDPM 5 forward draws)',
                     'definition': 'For each image and t: mean lesion PSNR and mean control PSNR over eligible lesions, then over 5 forward draws. '
                                   'D(t)=1-P(t)/P(0) for lesion and control; Delta=D_lesion-D_control; trapezoid over ascending log SNR '
                                   '(LinearBetaSchedule().log_snr) divided by its range.',
                     'unit': 'image (equal weight)', 'bootstrap': {'resamples': BOOT_B, 'seed': BOOT_SEED,
                         'indices': 'np.random.default_rng(20261023).integers(0,n,(20000,n))', 'interval': 'percentile 95%'},
                     'report': ['n images', 'mean', '95% interval', 'positive images', 'leave-one-image-out range of mean', 'per-image values']},
        'success_criterion': 'Replication of direction is supported if the 95% image-bootstrap interval lower bound of mean AUC_Delta is > 0. '
                             'Otherwise report as not replicated. No equivalence or paired test against IDRiD (different images); magnitudes are descriptive.',
        'secondary_prespecified': ['Same endpoint restricted to the 157 lesions flagged recoverability-eligible in led_stress_ddr_contrast (stricter ring rule); descriptive 95% interval',
                                   'Forward0 whole-image PSNR/SSIM by t; descriptive',
                                   'Reproducibility QC: forward0/reverse0 DDR jobs at t in {0,77,132,318,700} vs DDR contrast-experiment lambda=1 reverse0 records for the 14 overlapping images (same seeds/input)'],
        'missing_data': 'No imputation. Any non-finite lesion/control PSNR or failed job blocks the analysis; report rather than replace images.',
        'failure_rule': 'Stop on non-finite outputs; never alter cohort based on outcomes.',
        'jobs': len(rows), 'nfe': nfe,
    }
    atomic_json(OUT / 'design.json', design)
    atomic_json(OUT / 'volume.json', dict(total_jobs=len(rows), nfe=nfe, by_t={str(t): sum(1 for r in rows if r['t'] == t) for t in grid},
                                          planning_basis='frozen A64 E1 ~0.2 s/NFE at memory fraction .65 without sharing'))
    paths = [OUT / n for n in ['design.json', 'jobs.jsonl', 'cohort.json', 'cohort_audit.json', 'volume.json']]
    paths += [ckpt, REV1 / 'frozen_models.json', RR / 'cohort.json', MIN2 / 'resolved_design.json']
    paths += [l['mask_cache'] for l in eligible] + [i['cache'] for i in images]
    paths += [Path(__file__), ROOT / 'scripts/run_ddr_recoverability.py', ROOT / 'scripts/analyze_ddr_recoverability.py',
              ROOT / 'scripts/run_main_evaluation.py', ROOT / 'scripts/train_aptos_image_only.py', ROOT / 'scripts/train_ddr_image_only.py',
              ROOT / 'scripts/_pathfix.py', ROOT / 'scripts/inventory_ddr_archive.py']
    paths += sorted((ROOT / 'src').rglob('*.py'))
    atomic_json(OUT / 'plan_hashes.json', {str(Path(p).resolve()): sha(p) for p in paths})
    print(json.dumps(dict(summary=summary, jobs=len(rows), nfe=nfe), indent=1), flush=True)


if __name__ == '__main__':
    main()
