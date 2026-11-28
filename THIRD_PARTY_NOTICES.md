# Third-party code, weights and data

The code in this repository is released under the MIT licence (LICENSE). Nothing below is
redistributed here; each item must be obtained from its source and is subject to its own terms.

## Code and weights used by the experiments

| Item | Source | Licence | How it is used here |
|---|---|---|---|
| LED (learning enhancement from degradation; Cheng et al., arXiv:2303.04603) | https://github.com/QtacierP/LED, commit `c0755cd09a449746c39ac13c723fc2324edf1b72` | Apache License 2.0 (LICENSE file of the repository) | Not vendored. `src/analysis/diffusion_baselines.py` (class `LED`) imports `led/models/unet.py` and reads `led/models/default_config.yaml` from a separate checkout (`LED_REPO`) at run time. Its `sample_native` method re-implements, with the diffusers DDIM scheduler, the inference loop of LED's `led/pipelines/led_pipeline.py` (add noise to native time 800, then DDIM with eta = 0 over the 50-step schedule restricted to t <= 800); this is a modified re-implementation, attributed here as required by Apache-2.0 section 4. The adapter for externally corrupted inputs (`x_t / sqrt(alpha_bar_t)` as the condition, no clipping) is our own code. |
| LED weights `led.bin` (113,676,675 parameters) | https://github.com/QtacierP/LED/releases/download/weights/led.bin | Released by the LED authors with their repository; check their terms before use | Loaded with `torch.load(..., weights_only=True)` from `LED_CKPT`. |
| Fundus degradation model of Shen et al. (IEEE TMI 2021, "Modeling and Enhancing Low-Quality Retinal Fundus Images") | Copy in `degradation_code/` of https://github.com/BingyuYang/Retinal-Image-Enhancement-with-LDM, commit `37b19645317362982b9fd960f3d112882d700e7d` | **No licence file was found in that repository**; the licence of the original implementation was not verified | **Not included.** The re-implementation used in the paper is withheld for this reason. `src/analysis/native_degradation.py` (our code) only defines the interface and loads a user-provided implementation (`NATIVE_DEGRADATION_IMPL`); see third_party/README.md. |
| diffusers 0.14.0 | https://github.com/huggingface/diffusers | Apache License 2.0 | pip dependency (LED model classes and DDPM/DDIM schedulers). |
| torchvision ConvNeXt-Tiny | https://github.com/pytorch/vision | BSD 3-Clause | Architecture of the automated grader in `scripts/run_grader_proxy.py`. The grader weights are the authors' in-house model and are **not** released. |

Other pip dependencies (requirements.txt) are used unmodified under their own licences, e.g. PyTorch
(BSD-style), NumPy, SciPy, pandas, scikit-image, statsmodels, torchvision (BSD 3-Clause), Pillow
(MIT-CMU), OpenCV (Apache 2.0), Matplotlib (Matplotlib licence), PyYAML, pydantic, einops, gdown,
pytest (MIT), pyarrow, huggingface-hub, kagglehub (Apache 2.0), omegaconf (BSD 3-Clause), tqdm
(MPL 2.0 / MIT).

`src/analysis/diffusion_baselines.py` and `src/analysis/restoration_comparison.py` also contain adapters for
FD3, DRDD, CUNSB-RFIE, Context-OT and BM3D from a preliminary exploratory comparison (Appendix of the paper).
They are not used by any experiment reproduced here, load the upstream code from separate checkouts if
called, and vendor no upstream code.

## Datasets (not included)

| Dataset | Source | Terms |
|---|---|---|
| APTOS 2019 Blindness Detection | https://www.kaggle.com/c/aptos2019-blindness-detection | Kaggle competition rules; the competition data may not be redistributed |
| IDRiD (segmentation subset "A. Segmentation") | https://doi.org/10.21227/H25W98 | CC BY 4.0 |
| DDR | https://github.com/nkicsl/DDR-dataset | Terms stated by the dataset authors |
