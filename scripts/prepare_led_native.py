"""Freeze the native-input LED design before any manipulated-input outcome.

Input-only: samples and stores native degradation parameters, builds every
native input, audits its numeric range and CRN locality, writes design.json,
jobs.jsonl, volume.json and plan_hashes.json.  No model is loaded here.
"""
import _pathfix
import argparse, hashlib, json
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import numpy as np
from scipy.ndimage import binary_dilation
from run_main_evaluation import read, sha, atomic_json, contrast
from src.analysis.counterfactual import construct_counterfactual
from src.metrics.robust_contrast import local_ring
from src.analysis.native_degradation import native_condition, SEVERITY_TYPES
from run_led_native import (OUT, ROOT, SOURCE_COHORT, LED_REPO, LED_CKPT, LAMBDAS, resolve,
                                            load_image, load_mask, degradation_for, range_audit, draw_seed)

BLOCKS = {
    # block: (lesion list key, draws per degraded severity, native seeds)
    'P14_contrast': ('sentinel_official_test_one_per_image', 2, 8),
    'S26_contrast': ('mechanistic_minus_sentinel', 1, 4),
}
SEVERITIES = [0, 1, 2, 3]


def job_id(j):
    return hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[:24]


def main(seconds_per_job):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'plan_hashes.json').exists(), 'Frozen plan already exists'
    src = read(SOURCE_COHORT)
    ims = {i['image_id']: i for i in src['images']}
    ls = {l['lesion_id']: l for l in src['lesions']}
    sentinel = list(src['sentinel_official_test_one_per_image'])
    mech = list(src['mechanistic_one_per_image'])
    assert set(sentinel) <= set(mech) and len(sentinel) == 14 and len(mech) == 40
    chosen = {'sentinel_official_test_one_per_image': sentinel,
              'mechanistic_minus_sentinel': sorted(set(mech) - set(sentinel))}
    assert len(chosen['mechanistic_minus_sentinel']) == 26
    image_ids = sorted({ls[l]['image_id'] for l in mech})
    cohort = dict(source=str(SOURCE_COHORT), source_sha256=sha(SOURCE_COHORT),
                  images=[ims[i] for i in image_ids],
                  lesions=[l for l in src['lesions'] if l['image_id'] in image_ids],
                  primary_lesions=sentinel, secondary_lesions=chosen['mechanistic_minus_sentinel'])
    atomic_json(OUT / 'cohort.json', cohort)

    # Degradation parameters (input-only), one set per (image, draw), frozen from lambda=1.
    max_draws = max(v[1] for v in BLOCKS.values())
    params = {}
    for iid in image_ids:
        x1, fov = load_image(ims[iid])
        params[iid] = {}
        for d in range(max_draws):
            _, p = degradation_for(x1, fov, ims[iid]['seed_index'], d)
            assert p['seed'] == draw_seed(ims[iid]['seed_index'], d)
            params[iid][str(d)] = p
    atomic_json(OUT / 'degradation_params.json', params)

    jobs = []; inputs = {}; audit_rows = []
    for block, (key, draws, seeds) in BLOCKS.items():
        for lid in chosen[key]:
            lesion = ls[lid]; iid = lesion['image_id']; im = ims[iid]
            x1, fov = load_image(im); mask = load_mask(lesion); ring = local_ring(mask, 6)
            xs = {}
            for lam in LAMBDAS:
                xl = x1 if lam == 1.0 else construct_counterfactual(x1, mask, lam, ring_dilation_px=6, blend_width_px=2)[0]
                assert abs(contrast(xl, mask, ring) - lesion['achieved_contrasts'][LAMBDAS.index(lam)]) < 1e-6
                xs[lam] = xl
            for s in SEVERITIES:
                for d in ([0] if s == 0 else range(draws)):
                    region, _ = degradation_for(x1, fov, im['seed_index'], d)
                    p = params[iid][str(d)] if s else None
                    reach = (max(p['blur']['rad_w'], p['blur']['rad_h']) // 2) if s else 0
                    outside = ~binary_dilation(mask, iterations=4 + reach + 1)
                    base = native_condition(x1, region, p, s)
                    for lam in LAMBDAS:
                        cond = base if lam == 1.0 else native_condition(xs[lam], region, p, s)
                        ikey = f'{lid}|s{s}|d{d}|lam{lam}'
                        inputs[ikey] = hashlib.sha256(cond.tobytes()).hexdigest()
                        a = range_audit(cond, region, fov)
                        audit_rows.append(dict(block=block, lesion_id=lid, image_id=iid, severity=s, de_type=SEVERITY_TYPES[s],
                                               draw_index=d, **{'lambda': lam}, **a,
                                               crn_max_change_outside_local_support=float(np.max(np.abs(cond[outside] - base[outside]))),
                                               clean_input_contrast=lesion['achieved_contrasts'][LAMBDAS.index(lam)],
                                               native_input_contrast=contrast(cond, mask, ring),
                                               native_input_fov_mse=float(np.mean((cond[fov].astype(np.float64) - xs[lam][fov]) ** 2))))
                        for r in range(seeds):
                            j = dict(block=block, model='LED', image_id=iid, lesion_id=lid, severity=s, de_type=SEVERITY_TYPES[s],
                                     draw_index=d, draw_seed=draw_seed(im['seed_index'], d) if s else None,
                                     **{'lambda': lam}, native_index=r, native_seed=20_000_000 + r, input_key=ikey)
                            j['job_id'] = job_id(j); jobs.append(j)
    assert len({j['job_id'] for j in jobs}) == len(jobs)
    assert all(r['crn_max_change_outside_local_support'] == 0.0 for r in audit_rows), 'CRN locality failed'
    (OUT / 'jobs.jsonl').write_text(''.join(json.dumps(j) + '\n' for j in jobs), encoding='utf-8')
    atomic_json(OUT / 'inputs_manifest.json', inputs)

    # Input-range audit summary (input only).
    import pandas as pd
    df = pd.DataFrame(audit_rows); df.to_csv(OUT / 'input_range_audit_per_input.csv', index=False)
    by = []
    for (block, s), g in df.groupby(['block', 'severity']):
        psnr = 10 * np.log10(4 / g.native_input_fov_mse.clip(lower=1e-30))
        by.append(dict(block=block, severity=int(s), de_type=SEVERITY_TYPES[int(s)], inputs=len(g),
                       min_value=float(g['min'].min()), max_value=float(g['max'].max()),
                       max_fraction_outside_native_range_fov=float(g.fraction_outside_native_range_fov.max()),
                       mean_fraction_at_bound_fov=float(g.fraction_at_bound_fov.mean()),
                       max_fraction_at_bound_fov=float(g.fraction_at_bound_fov.max()),
                       median_native_input_fov_psnr_vs_clean=float(np.median(psnr[np.isfinite(psnr)])) if np.isfinite(psnr).any() else None,
                       crn_max_change_outside_local_support=float(g.crn_max_change_outside_local_support.max())))
    atomic_json(OUT / 'input_range_audit.json', dict(
        audit_type='Pre-outcome input-only audit of every distinct native LED condition (all lambdas, severities, draws)',
        native_range='[-1,1] = LED _normalize((u-0.5)/0.5) of RGB in [0,1]; degradation clips to [0,1] at every stage',
        comparison_to_stress_test='Earlier adapter (led_input_audit): mean 49.98% / 93.38% FOV RGB values outside [-1,1] at external t=318/700',
        distinct_inputs=len(df), any_value_outside_native_range=bool((df['max'] > 1).any() or (df['min'] < -1).any()),
        by_block_severity=by,
        caveat='Numeric range compliance does not prove distributional similarity to LED training images (EyeQ, CycleGAN-learned degradations).'))

    volume = dict(total=len(jobs), by_block=dict(Counter(j['block'] for j in jobs)),
                  seconds_per_job_pilot=seconds_per_job, gpu_hours=len(jobs) * seconds_per_job / 3600,
                  primary_gpu_hours=sum(j['block'] == 'P14_contrast' for j in jobs) * seconds_per_job / 3600,
                  basis='Pilot timing on non-SE images while GPU shared with other experiments; not a guarantee')
    atomic_json(OUT / 'volume.json', volume)
    design = build_design(volume)
    atomic_json(OUT / 'design.json', design)

    paths = [OUT / n for n in ['design.json', 'jobs.jsonl', 'cohort.json', 'degradation_params.json', 'inputs_manifest.json',
                               'input_range_audit.json', 'input_range_audit_per_input.csv', 'volume.json', 'runtime_selftest.json']]
    paths += [SOURCE_COHORT, LED_CKPT, Path(__file__), ROOT / 'scripts/run_led_native.py',
              ROOT / 'scripts/analyze_led_native.py', ROOT / 'scripts/run_main_evaluation.py',
              ROOT / 'scripts/analyze_main_evaluation.py', ROOT / 'scripts/_pathfix.py',
              ROOT / 'src/analysis/native_degradation.py', ROOT / 'src/analysis/diffusion_baselines.py',
              ROOT / 'src/analysis/restoration_comparison.py', ROOT / 'src/analysis/counterfactual.py',
              ROOT / 'src/metrics/robust_contrast.py']
    paths += sorted((LED_REPO / 'led').rglob('*.py')) + sorted((LED_REPO / 'led').rglob('*.yaml'))
    # Third-party source of the degradation model (hashed for provenance only; see third_party/README.md).
    from src.utils.paths import SHEN_DEGRADATION_DIR
    paths += sorted(SHEN_DEGRADATION_DIR.glob('*.py'))
    from src.utils.paths import NATIVE_DEGRADATION_IMPL
    paths += [NATIVE_DEGRADATION_IMPL]  # user-provided implementation of the degradation model
    for im in cohort['images']:
        paths.append(resolve(im['cache']))
    for l in cohort['lesions']:
        if 'mask_cache' in l: paths.append(resolve(l['mask_cache']))
    hashes = {str(Path(p).resolve()): sha(p) for p in paths}
    atomic_json(OUT / 'plan_hashes.json', hashes)
    atomic_json(OUT / 'freeze_record.json', dict(utc=datetime.now(timezone.utc).isoformat(), plan_hashes_sha256=sha(OUT / 'plan_hashes.json'),
                files_hashed=len(hashes), outcomes_on_manipulated_inputs_before_freeze=0,
                pilot='outputs/led_native/pilot (non-SE IDRiD_01/02, lambda=1 only; excluded)'))
    print(json.dumps(volume, indent=2), flush=True)


def build_design(volume):
    return dict(
        title='Native-input evaluation of a larger public fundus diffusion model (LED) with aligned estimands',
        frozen_utc=datetime.now(timezone.utc).isoformat(),
        model_choice=dict(
            chosen='LED (Cheng et al., arXiv 2303.04603; github.com/QtacierP/LED), released led.bin',
            parameters=113_676_675, relative_size='7.2x A64 (15,741,315)',
            training='Conditional DDPM (epsilon, linear beta, T=1000) trained on EyeQ Good images paired with CycleGAN-learned degradations of EyeQ Usable-quality appearance (paper Sec. 3.1-3.2); exact released-weight image list unavailable',
            native_task='Fundus image enhancement: degraded fundus RGB -> high-quality fundus RGB at 512x512',
            reasons=[
                'Largest available public fundus diffusion checkpoint whose native task (restore a degraded fundus image toward its clean version) admits our estimands: a clean reference exists, the corruption is applied to a clean image, and lesion contrast can be manipulated before corruption.',
                'Its authors define the native test-time corruption explicitly: all quantitative test sets were degraded with the Shen et al. (TMI 2020) model, which is available in the repository (RetinalLDM/degradation_code) and has parameter ranges we keep unchanged.',
                'Native input range is fixed and checkable: RGB in [0,1] normalised to [-1,1]; the Shen model clips to [0,1], so every condition is in range by construction (verified for all inputs).',
                'Native stochasticity is explicit (seeded initial noise at t=800, eta=0 DDIM), so U_diff is defined over native seeds.',
                'It is the model already reported as an inconclusive adapter stress test, so the native rerun directly tests whether that result reflected the adapter.',
            ],
            rejected={
                'FD3': 'Direct-diffusion enhancer (deterministic, 10 NFE) trained to output CLAHE-enhanced targets; its native output deliberately changes local contrast, so S is confounded by the target transform; no U_diff (deterministic); parameter count not larger in a way that adds a distinct test.',
                'DRDD': 'All-in-one natural-image restoration model at 256 px (task "noise" used before); not a fundus model and not native resolution, so neither the domain nor the input would be native.',
                'CUNSB-RFIE': 'Unpaired Schroedinger-bridge enhancer at 256 px trained on real low/high-quality EyeQ pairs without an explicit synthetic corruption model; requires downsampling our 512 inputs and has no checkable native corruption with a severity axis.',
            }),
        native_pipeline=dict(
            input_geometry='Study preprocessing (FOV crop, aspect-preserving resize, pad to 512x512) = LED native 512x512; no resizing applied',
            contrast_manipulation='construct_counterfactual on the clean [-1,1] image, lambda in {0.5,1,1.5}, ring 6 px, feather 2 px, BEFORE degradation (unchanged from the main study)',
            degradation='Shen et al. 2020 model (implementation interface: src/analysis/native_degradation.py): DE_COLOR (brightness U[0.7,1.2], contrast U[0.6,1.4], saturation U[0.6,1.4]) -> DE_HALO -> DE_HOLE -> DE_SPOT (5-10 spots) -> DE_BLUR (sigma U[5,15]) -> fundus-mask; order and ranges unchanged',
            severity_ladder={str(k): v for k, v in SEVERITY_TYPES.items()},
            severity_definition='Nested Shen types sharing one parameter draw: s0 none (mask only), s1 "100" blur, s2 "101" illumination+blur, s3 "111" illumination+spots+blur (full model). Ordinal axis 0..3.',
            crn='Parameters and image-dependent constants frozen from the lambda=1 clean image per (image, draw) and reused across lambda and severity; prepare verifies cond(lambda) == cond(1) exactly outside lesion dilation(4 px) + blur reach.',
            region_mask='Shen/EyeQ get_mask_BZ on clean lambda=1 image united with the study FOV mask (prevents blacking out study-defined fundus pixels at truncated IDRiD borders)',
            deviations_from_source=['float64 arithmetic without uint8/JPEG round trip', 'parameters frozen from lambda=1 for CRN', 'region mask union with study FOV', 'degradation types restricted to the nested 100/101/111 ladder (010, 001, 011, 110 not used)'],
            led_inference='Author loop transcribed in src/analysis/diffusion_baselines.LED.sample_native (author-pipeline parity checked in pilot): condition in [-1,1]; seeded N(0,I) at native t=800 via scheduler.add_noise; DDIM 50-step schedule restricted to t<=800 (41 NFE); eta=0; output (y/2+0.5).clip(0,1) -> [-1,1]; fp32; batch 1; memory fraction 0.35',
            difference_from_stress_test='The stress test fed LED x_t/sqrt(alpha_bar_t) from our VP Gaussian schedule (additive noise SD 1.36 at t=318, 12.02 at t=700; 50%/93% of FOV RGB values outside [-1,1]). Here LED receives only Shen-degraded RGB images in [0,1]->[-1,1] (0% outside range by construction), i.e. the corruption family its authors used for evaluation; our Gaussian schedule is not used anywhere.'),
        cohort=dict(
            primary='P14_contrast: 14 official-test IDRiD images, one SE lesion each (sentinel_official_test_one_per_image; identical to the LED stress-test and A32/A64 capacity subset)',
            secondary='S26_contrast: remaining 26 SE images of the 40-image cohort, one lesion each (mechanistic_one_per_image minus sentinel)',
            recoverability_lesions='lambda=1 jobs additionally measure every recoverability-eligible SE lesion of the image (150 lesions over 40 images when both blocks complete)',
            selection='Fixed before this experiment from annotations and input QC only; no LED outcomes'),
        sampling=dict(
            P14_contrast='severity 0 (1 draw) + severities 1-3 x 2 degradation draws; 3 lambdas; 8 native seeds (20000000-20000007)',
            S26_contrast='severity 0 + severities 1-3 x 1 draw; 3 lambdas; 4 native seeds (20000000-20000003)',
            budget_reason='Pilot under shared GPU measured ~16 s/job (4.6 s when the GPU was free in the stress test); seeds reduced from the stress-test 16 to 8 (P14) and 4 (S26) to keep the whole run <= ~20 h. The main study showed small 8-vs-16-seed differences, but 8 seeds is not shown to be equivalent.',
            degradation_draw_seed='31000000 + 100*cohort seed_index + draw_index',
            native_seeds_note='Seed values are the first 8 of the stress-test LED contrast block; s0 is therefore a near-replicate of stress-test external t=0 (which added N(0,0.01^2) noise)',
            job_order='P14 first (by image, severity, draw, lambda, seed), then S26'),
        estimands=dict(
            S='Per (image, severity, draw): mean over native seeds of the 3-point OLS slope of output lesion contrast on achieved CLEAN input contrast c_k (median lesion minus median 6-px ring, RGB pooled, [-1,1] scale); averaged over draws per image. Identical to analyze_main_evaluation.contrast_stats.',
            S_in='Slope of native (degraded) INPUT contrast on clean contrast per (image, severity, draw); deterministic; describes attenuation by the degradation alone.',
            S_restore='S - S_in: change in contrast response attributable to LED beyond the degraded input (descriptive decomposition).',
            U_diff='Per (image, severity, draw): sample SD over native seeds of R_r=(y_3r-y_1r)/(c_3-c_1); averaged over draws per image (LED is stochastic through its native initial noise).',
            L='Range of seed-mean output contrasts / input-contrast range (as main study).',
            AUC_native='Per image: lesion and control PSNR (output vs clean lambda=1 image, boxes as main study, averaged over eligible lesions, draws and seeds) at s0..s3; D(s)=1-P(s)/P(0); trapezoid of D_lesion-D_control over the equally spaced ordinal severity 0..3 divided by 3 (analysis uses auc_delta from analyze_main_evaluation with axis [0,1,2,3]). Positive = greater normalised degradation in lesion regions.',
            restoration_gain_difference='Secondary: mean over s1-s3 of [(P_out-P_in)_lesion - (P_out-P_in)_control], separating LED behaviour from lesion-vs-control damage already present in the degraded input.',
            native_reference='Whole-image FOV PSNR and SSIM of LED output vs clean, compared with degraded input vs clean (lambda=1, averaged over draws and seeds per image), at each severity.'),
        endpoints=dict(
            gate_native_reference_check='Primary 14 images, s3: paired image-level FOV PSNR gain (output minus degraded input, both vs clean). PASS if image-bootstrap 95% lower bound > 0. SSIM gain and s1/s2 reported descriptively.',
            primary=[
                'E1 Delta_S = S(s3) - S(s0) (analogue of S(318) - S(0))',
                'E2 AUC_native (lesion-vs-control integrated relative degradation over s0..s3)',
                'E3 Delta_U = U_diff(s3) - U_diff(s0)'],
            primary_population='P14 (14 images); inference: image bootstrap 20,000 resamples, seed 20261111, 95% percentile intervals and Bonferroni 98.3333% intervals for E1-E3',
            secondary=['S, S_in, S_restore, U_diff, L at each severity (P14)', 'paired S(s)-S(s0) for s1, s2',
                       'restoration_gain_difference (P14)', 'all of the above on the 40-image union P14+S26 (unequal draws/seeds across blocks; descriptive) only if every S26 job completed',
                       'bridge: S(s0) versus stress-test external t=0 S on the same 14 lesions (descriptive)',
                       'input-range audit and native reference at every severity']),
        interpretation_rules=dict(
            gate='If the gate fails (lower bound <= 0), LED is reported as evaluated under native inputs but without demonstrated native-task benefit on this cohort; E1-E3 remain reported but are not described as a working-model replication.',
            E1='Upper 98.33% bound < 0: contrast-response attenuation with native degradation replicated in LED. Lower bound > 0: opposite direction. Otherwise inconclusive. Report S_in alongside: attenuation present in the degraded input itself is not attributed to the generative prior.',
            E2='Lower bound > 0: lesion-specific relative degradation reproduced in LED under native corruption; upper < 0: opposite; else inconclusive. Use restoration_gain_difference to judge whether a difference is inherited from the degradation.',
            E3='Bounds as above for change in native-seed variability; LED variability (initial-noise, eta=0) is not pooled with A64 reverse-sampler variability.',
            general=['No equivalence or capacity-causal claim: LED differs from A64 in objective (conditional enhancement), training data and corruption family.',
                     'Native Shen degradation is a different corruption from VP Gaussian noise; agreement or disagreement concerns the estimands, not the same corruption.',
                     'Pilot outputs (non-SE images, lambda=1) are excluded.',
                     'Failed/nonfinite jobs stop the run; cohort is never replaced based on outcomes.']),
        pilot=dict(location='outputs/led_native/pilot/pilot_log.jsonl', images=['IDRiD_01', 'IDRiD_02 (no SE annotation; outside the 40-image cohort)'],
                   conditions='lambda=1 only, s0-s3, draw 0, seeds 0-1; 16 LED calls + 1 author-pipeline parity call',
                   used_for=['pipeline debugging', 'timing (~16 s/job with two other GPU jobs)', 'memory (1.83 GiB peak)', 'author LEDPipeline parity (max |diff| 4.0e-4 on [0,1] output)'],
                   observed_and_disclosed='Whole-image PSNR gain over the degraded input at s2/s3 was positive for IDRiD_01 (~+1.6 dB) and slightly negative for IDRiD_02 (~-0.5 dB); the gate definition was NOT changed after seeing this.',
                   excluded_from_analysis=True),
        stopping='Run all P14 jobs first. S26 is opportunistic; if it is incomplete when analysis is run, secondary 40-image results are flagged incomplete and not reported as estimates.',
        block_order=['P14_contrast', 'S26_contrast'],
        volume=volume)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--seconds-per-job', type=float, required=True); a = p.parse_args()
    main(a.seconds_per_job)
