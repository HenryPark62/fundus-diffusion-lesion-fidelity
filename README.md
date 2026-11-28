# Lesion-level fidelity of diffusion denoising reconstruction in retinal fundus images

Code for the paper *"Lesion-Level Fidelity of Diffusion Denoising Reconstruction in Retinal Fundus
Images: Soft-Exudate Recoverability and Sampler Stochasticity"* (submitted). It contains the U-Net denoiser and the
DDPM/DDIM samplers, the training of the two APTOS-trained denoisers (A32, A64), the forward corruption
and reconstruction runs, lesion and control region construction, the recoverability and
contrast-sensitivity measures and their statistics, the DDR replication, the LED stress test and
native-input check, the exploratory grader proxy, and the scripts that make the tables and figures.

No data, images, masks, model weights or experiment outputs are included (see "Not included").

## Contents

```
src/                 library code
  diffusion/         unet.py (noise-prediction U-Net), schedules.py (linear beta schedule),
                     base_sampler.py (forward corruption), ddpm.py, ddim.py, model_wrapper.py, training.py
  data/              IDRiD loader, fundus field-of-view crop / resize / pad (preprocessing.py), augmentation
  analysis/          lesion components and matched controls (lesion_roi.py), contrast manipulation
                     (counterfactual.py), LED adapter (diffusion_baselines.py), interface to the fundus
                     degradation model (native_degradation.py; implementation not included)
  metrics/           median lesion-minus-ring contrast (robust_contrast.py), PSNR/SSIM
  utils/paths.py     every external location (data, third-party code, private weights); set by environment variables
scripts/             pipeline steps, in the order listed below (flat folder; scripts import each other)
paper/               manuscript_values.py (all table values), per-time analysis, LaTeX tables A7-A8, figures/
configs/             IDRiD preprocessing, training configurations of A32/A64 as resolved, LED adapter settings,
                     the design record of the cohort stage
tests/               analytic and CPU tests (pytest)
third_party/README.md how to obtain LED and the degradation model (nothing vendored)
CODE_PROVENANCE.tsv  SHA-256 of the original file behind each released file, and whether the runs locked it
```

## Setup

Experiments ran on Windows 11 with Python 3.12.10 and one NVIDIA GeForce RTX 5070 Ti (16 GB), PyTorch
2.11.0 with CUDA 12.8. All reconstructions used 32-bit floating point and batch size one.

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt                           # or: conda env create -f environment.yml
python -m pytest -q                                       # CPU tests, about 20 s, no data needed
```

`requirements.txt` lists the versions used. torch, CUDA and the GPU are recorded in the training
provenance of A32/A64; the other versions were read from the experiment environments afterwards (they were
not recorded per run). The LED experiments ran in a second environment that added diffusers 0.14.0,
huggingface-hub 0.25.2, omegaconf 2.4.0 and einops 0.8.2.

Run every command from the repository root. Large outputs go to `outputs/`; make it a symbolic link to a
disk with enough space (the main reconstruction runner refuses to run with less than 100 GiB free; its saved
records took about 16 GB).

## Data and expected layout

| Dataset | Source | Used for |
|---|---|---|
| APTOS 2019 Blindness Detection (Kaggle competition) | https://www.kaggle.com/c/aptos2019-blindness-detection | training and validation images of A32/A64 (no labels used) |
| IDRiD, segmentation part "A. Segmentation" | https://doi.org/10.21227/H25W98 (IEEE DataPort; CC BY 4.0) | evaluation (81 images, soft-exudate masks) |
| DDR, official archive | https://github.com/nkicsl/DDR-dataset | replication on the lesion-segmentation test set; exclusion of near-duplicates |

```
data/                                   (DATA_ROOT; each entry can be moved with its own variable)
  APTOS2019/                            APTOS_DIR: aptos2019-blindness-detection.zip, extracted to train.csv,
                                        test.csv, train_images/*.png, and _audit/ (written by step 2)
  IDRiD/A. Segmentation/                IDRID_SEG_DIR: "1. Original Images/{a. Training Set,b. Testing Set}",
                                        "2. All Segmentation Groundtruths/..." (official folder names)
  DDR_official/archives/                DDR_ARCHIVE_DIR: DDR-dataset.zip.001 ... DDR-dataset.zip.010 (read in place)
  DDR/images/{train,val,test}/*.jpg     DDR_LESION_DIR: 383/149/225 lesion-segmentation images (step 4)
third_party/LED, third_party/led.bin    LED_REPO, LED_CKPT (see third_party/README.md)
third_party/RetinalLDM/degradation_code SHEN_DEGRADATION_DIR (upstream source of the degradation model)
third_party/native_degradation_impl.py NATIVE_DEGRADATION_IMPL (your implementation; LED native-input steps only)
private/grader/                         GRADER_CKPT, GRADER_PREDICTIONS_CSV, GRADER_DATA_DIR (grading proxy only)
```

Kaggle's competition rules do not allow the APTOS data to be redistributed; every user must download it.

## Pipeline

The runners are resumable and fail closed: each stage first writes a frozen plan with SHA-256 hashes of its
inputs, code and checkpoints (`plan_hashes.json`), refuses to overwrite an existing plan, re-verifies every
hash before running, and marks a job complete only after its output has been written and hashed. Do not edit
code between writing a plan and running it. Output folder names are those of the published run.

**Data (CPU)**
1. `python scripts/download_official_aptos.py` (needs Kaggle credentials and accepted competition rules)
2. `python scripts/prepare_official_aptos_archive.py` (extract and audit the archive)
3. Download IDRiD "A. Segmentation" by hand into `IDRID_SEG_DIR`.
4. `python scripts/download_official_ddr.py`, then `python scripts/extract_ddr_lesion_images.py`
5. `python scripts/build_idrid_ma_manifest.py --config configs/experiments/phase0a_idrid_ma_qc.yaml`
   (IDRiD image list, `outputs/data_qc/idrid_ma_manifest.csv`)
6. `python scripts/train_aptos_image_only.py prepare` and `... verify` (APTOS 3087/423 split; excludes images
   sharing an identifier with, or within perceptual-hash distance 4 of, any IDRiD or DDR image; keeps
   duplicate groups together). Do not run its `train` mode (an earlier model, not used in the paper).

**Training (GPU)**
7. `python scripts/train_aptos_capacity.py --width 32` (A32) and
   `python scripts/train_aptos_capacity_memory.py --width 64` (A64; identical except activation
   recomputation, `scripts/capacity_memory.py`, to fit the GPU). Seed 1234, AdamW 2e-4, cosine schedule over
   77,175 updates, effective batch 4, mixed precision; the checkpoint with the lowest validation noise loss is
   kept (`checkpoints/best.pt`). Resolved settings: `configs/training/`.
   Optional: `python scripts/check_capacity_recomputation.py`.

**Main evaluation on IDRiD: 79,900 reconstructions (A64 and A32)**
8. `python scripts/prepare_cohort.py` (81 images, 150 recoverability lesions, matched controls,
   contrast-manipulation input checks, one lesion per image for the contrast experiments)
9. `python scripts/freeze_models.py watch` (checks and freezes both checkpoints, short GPU timing pilot)
10. `python scripts/plan_main_evaluation.py` (job list: times, forward and reverse seeds, eta sweep,
    robustness blocks), then `python scripts/write_runtime_lock.py`
11. `python scripts/run_main_evaluation.py selftest` and `python scripts/run_main_evaluation.py run`
12. Analysis (CPU), all into `A=outputs/main_evaluation/analysis/main`:
    `python scripts/summarize_recoverability.py`,
    `python scripts/audit_main_evaluation.py --out $A`,
    `python scripts/analyze_main_evaluation.py --out $A` (estimands, 20,000 image-bootstrap resamples, seed
    20261023, Bonferroni intervals for the three primary endpoints, mixed models),
    `python scripts/analyze_main_supplement.py --out $A` (independent recomputation, ring and texture
    checks, official-test subset)

**LED adapter stress test and DDR contrast experiment: 6,650 reconstructions**
13. `python scripts/inventory_ddr_archive.py`, `python scripts/prepare_led_stress_ddr_contrast.py`
14. `python scripts/run_led_stress_ddr_contrast.py`
15. `python scripts/analyze_led_recoverability.py`, `python scripts/analyze_led_stress_ddr_contrast.py`
    (bootstrap seed 20261108), `python scripts/audit_led_inputs.py` (LED input-range audit)

**LED with native inputs: 3,600 reconstructions** (needs the degradation model: `third_party/README.md`;
without it these scripts stop with an explicit ImportError when the degradation is first used)
16. `python scripts/run_led_native.py selftest`; optional timing pilot
    `python scripts/run_led_native.py pilot` (non-soft-exudate images only)
17. `python scripts/prepare_led_native.py --seconds-per-job 16`
    (the value only fills the time estimate; 16 s was measured on a shared GPU)
18. `python scripts/run_led_native.py run`, `python scripts/analyze_led_native.py`

**DDR recoverability: 2,940 reconstructions**
19. `python scripts/prepare_ddr_recoverability.py`,
    `python scripts/run_ddr_recoverability.py selftest`, `... run`,
    `python scripts/analyze_ddr_recoverability.py`

**Automated grading proxy: 728 reconstructions (needs a grader; see "Not included")**
20. `python scripts/run_grader_proxy.py plan`, `... selftest`, `... all`
21. Post hoc time-zero reference: `python scripts/run_grader_proxy_t0.py plan`, `... selftest`,
    `... grade`, then `python scripts/analyze_grader_proxy_t0.py`

**Tables and figures**
22. `python paper/per_time_lesion_control.py`, `python paper/manuscript_values.py`,
    `python paper/make_tables_a7_a8.py`
23. `python paper/figures/recon_examples.py` (GPU; recomputes the jobs of lesion IDRiD_59_L04 and checks
    them against the saved records), then the `paper/figures/plot_*.py` and `replot_mech_external.py` scripts.
    Figures go to `paper/figures/out/` (`FIGURE_DIR`), tables to `paper/tables_generated/` (`TABLE_DIR`).

## Manuscript tables and figures

`paper/manuscript_values.py <name>` prints each table from the saved analysis files. Run on the analysis files
of the published run it reproduces every value of Tables 2-5 and A1-A8 (A7 and A8 also as LaTeX by
`paper/make_tables_a7_a8.py`, number for number), and the figure scripts reproduce the submitted Figs. 1-7 (600 dpi PNG) pixel for pixel.

| Item | Values computed by | Read from (under `outputs/`) | Printed / drawn by |
|---|---|---|---|
| Table 1 (overview) | descriptive; reconstruction counts are the job lists of steps 10, 13, 17, 19, 20 | `*/jobs.jsonl` | - |
| Table 2 (primary endpoints) | `analyze_main_evaluation.py` | `main_evaluation/analysis/main/primary_endpoints.json` | `manuscript_values.py primary` |
| Table 3 (quality) | `analyze_main_evaluation.py` | `.../E1.json` (`whole_quality`, `lesion_quality`) | `manuscript_values.py quality` |
| Table 4 (contrast response) | `analyze_main_evaluation.py` | `.../mechanism_curves.json`, `.../input_QC_and_L2.json` (pixel norm ratio) | `manuscript_values.py mechanisms` |
| Table 5 (14-image cohorts) | `analyze_led_stress_ddr_contrast.py` | `led_stress_ddr_contrast/analysis/contrast_summary.json` | `manuscript_values.py external` |
| Table A1 (per time) | `paper/per_time_lesion_control.py` | `main_evaluation/analysis/E1/image_curves.json` | `manuscript_values.py pertime` |
| Table A2 (reverse seeds) | `analyze_main_evaluation.py` | `.../robustness_paired.json` | `manuscript_values.py repeats` |
| Table A3 (forward realizations) | `analyze_main_evaluation.py` | `.../eta_paired_differences.json`, `.../forward_auc.json` | `manuscript_values.py forward` |
| Table A4 (step cap) | `analyze_main_evaluation.py` | `.../robustness_paired.json` | `manuscript_values.py steps` |
| Table A5 (ring definition) | `analyze_main_supplement.py` | `.../ring_eta_paired.json` | `manuscript_values.py ring` |
| Table A6 (denominator) | `analyze_main_evaluation.py` | `.../denominator_sensitivity.json` | `manuscript_values.py denominator` |
| Table A7 (LED native inputs) | `analyze_led_native.py` | `led_native/analysis/led_native_results.json` | `make_tables_a7_a8.py`, `manuscript_values.py lednative` |
| Table A8 (grading proxy) | `analyze_grader_proxy.py`, `analyze_grader_proxy_t0.py` | `grader_proxy/analysis/grader_proxy.json`, `amendment_01.json` | `make_tables_a7_a8.py`, `manuscript_values.py grading` |
| Text-only values (slopes, area regression, DDIM vs DDPM, capacity, mixed models, LED and DDR recoverability, input audit) | analysis scripts above; texture and baseline strata in `analyze_main_supplement.py` | see `text_values()` in `manuscript_values.py` | `manuscript_values.py text` |
| Fig. 1 (overview) | `paper/figures/recon_examples.py` (panel b data) | `FIGURE_DIR/recon_examples.npz` | `plot_overview.py` |
| Fig. 2 (architecture) | `recon_examples.py` | same | `plot_architecture.py` |
| Fig. 3 (IDRiD annotations) | - | IDRiD images and masks | `plot_dataset.py` (with `dataset_figure_base.py`) |
| Fig. 4 (reconstruction examples) | `recon_examples.py` | same | `plot_examples.py` |
| Fig. 5 (recoverability) | `summarize_recoverability.py`, `analyze_ddr_recoverability.py`, `analyze_led_recoverability.py` | `E1/image_curves.json`, `ddr_recoverability/analysis/image_curves.json`, `led_stress_ddr_contrast/analysis/LED_image_AUC.csv` | `plot_recoverability.py` |
| Fig. 6 (contrast response) | `analyze_main_evaluation.py` | `.../mechanism_curves.json` | `replot_mech_external.py` |
| Fig. 7 (14-image cohorts) | `analyze_led_stress_ddr_contrast.py` | `led_stress_ddr_contrast/analysis/contrast_summary.json` | `replot_mech_external.py` |

`paper/posthoc_grading_link.py` is an exploratory check (does the grade change track lesion attenuation?)
that informed the Discussion; it is not reported as a result.

The preliminary analyses summarized in the appendix section "Preliminary Analyses and Changes in Scope"
(an earlier model trained on 46 IDRiD images, the four-lesion-class screen, the resolution comparison and the
four-model comparison) used an earlier code base and are not part of this release.

## Hardware and run times (published run, one RTX 5070 Ti, GPU often shared between experiments)

| Step | Work | Time |
|---|---|---|
| A32 training | 77,175 updates | about 16 h (peak 5.3 GiB allocated) |
| A64 training | 77,175 updates, activation recomputation | about 38 h (peak 4.1 GiB allocated) |
| Main evaluation | 79,900 reconstructions, at most 100 network evaluations each | planned 306 GPU-hours; 15 days wall clock including interruptions |
| LED adapter + DDR contrast | 6,650 | about 20 h |
| LED native inputs | 3,600 | about 9 h (9-16 s per job on a shared GPU) |
| DDR recoverability | 2,940 | about 11 h |
| Grading proxy | 728 + grading | about 8.5 GPU-hours |
| Analyses, tables, figures | CPU | minutes to about an hour each |

## Not included

* **Data**: APTOS, IDRiD and DDR images, masks and every derived array (Kaggle rules for APTOS; IDRiD and DDR are
  available from their sources).
* **Weights**: the A32 and A64 checkpoints are not released; they are available from the corresponding author on
  reasonable request. The LED weights come from the LED authors' release.
* **Fundus degradation model** (LED native-input experiment): the published run used a float64 re-implementation
  of the Shen et al. degradation model written from the RetinalLDM repository (commit 37b1964). That repository
  has no licence file, so the re-implementation is not distributed; `src/analysis/native_degradation.py`
  specifies the interface it implemented and `third_party/README.md` explains how to obtain the upstream code.
  Table A7 therefore cannot be recomputed from this repository alone.
* **Automated grader**: the grader of the grading proxy is the authors' in-house five-class ConvNeXt-Tiny
  model (not published); its weights, its saved predictions and its data split are not released, so steps 20-21
  cannot be repeated exactly. `scripts/run_grader_proxy.py` defines the architecture (torchvision
  `convnext_tiny`, last layer 768 -> 5) and the preprocessing (224 x 224, ImageNet normalization); any checkpoint
  stored as `{'model': {'model.<parameter>': tensor}}` can be supplied through `GRADER_CKPT`. Its self-test also
  needs `GRADER_PREDICTIONS_CSV` and `GRADER_DATA_DIR` (see `src/utils/paths.py`).
* **Experiment outputs and run records** (cohort manifests, job lists, per-reconstruction records, hashes): kept
  by the authors and available on reasonable request.

## Changes from the original code

The scripts are the versions that produced the published results; `CODE_PROVENANCE.tsv` lists, for each file,
the SHA-256 of that original and whether the runs' own hash locks recorded it (the mapping to the original
names is kept by the authors). The released copies differ only in:
* neutral names for scripts, output folders and experiment blocks (for example `outputs/main_evaluation`,
  `outputs/led_stress_ddr_contrast`, `outputs/led_native`, `outputs/ddr_recoverability`, `outputs/grader_proxy`;
  blocks `LED_recoverability`, `LED_contrast`, `DDR_contrast`); the archived run records use the original names;
* machine-specific paths replaced by `src/utils/paths.py` (environment variables with repository-relative
  defaults); `make_tables_a7_a8.py`, `per_time_lesion_control.py` and the figure scripts write to
  `TABLE_DIR`/`FIGURE_DIR`;
* hashes of internal protocol documents that are not part of the release are recorded only if the document
  exists; three design or lock files that were written by hand in the published run are optional or replaced
  (`configs/main_cohort_design.json`, `scripts/write_runtime_lock.py`, the readiness check in
  `freeze_models.py`); checks against the published manifest and checkpoint hashes print a note instead
  of stopping, because a new data preparation stores different local paths;
* the LED settings are read from `configs/led_adapter.json`;
* Markdown summaries written by the analysis scripts are in English (`SUMMARY.md` instead of a Korean
  `SUMMARY_KR.md`), docstrings and comments were edited, and identifying comments were removed;
* the re-implementation of the degradation model was replaced by an interface (`src/analysis/native_degradation.py`);
* added: `scripts/write_runtime_lock.py`, `scripts/extract_ddr_lesion_images.py`, `paper/manuscript_values.py`,
  `src/analysis/native_degradation.py`, `tests/test_smoke_cpu.py`.

## Licence

MIT (LICENSE) for the code in this repository. Third-party code, weights and datasets keep their own terms
(THIRD_PARTY_NOTICES.md).
