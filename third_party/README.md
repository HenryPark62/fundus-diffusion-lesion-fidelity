# third_party/ (not included; obtain yourself)

Default locations used by `src/utils/paths.py`; set `LED_REPO`, `LED_CKPT` or `SHEN_DEGRADATION_DIR`
to use other locations.

```bash
# LED code (Apache-2.0), the commit used in the paper
git clone https://github.com/QtacierP/LED.git third_party/LED
git -C third_party/LED checkout c0755cd09a449746c39ac13c723fc2324edf1b72

# LED weights released by the LED authors (113,676,675 parameters)
curl -L -o third_party/led.bin https://github.com/QtacierP/LED/releases/download/weights/led.bin

# Source of the fundus degradation model of Shen et al. (no licence file in this repository)
git clone https://github.com/BingyuYang/Retinal-Image-Enhancement-with-LDM.git third_party/RetinalLDM
git -C third_party/RetinalLDM checkout 37b19645317362982b9fd960f3d112882d700e7d
```

## Fundus degradation model (LED native-input experiment only)

The LED authors degraded their test sets with the model of Shen et al. (IEEE TMI 2021). The copy used for the
paper is `degradation_code/` of the RetinalLDM checkout above (`degrad_de.py`: `DE_COLOR`, `DE_HALO`, `DE_HOLE`,
`DE_SPOT`, `DE_BLUR` and the `DE_process` order; `utils_de.py`: `get_mask_BZ`). Because that repository has no
licence file, our float64 re-implementation is not distributed. Our scripts call the model only through
`src/analysis/native_degradation.py`, which loads `third_party/native_degradation_impl.py` (or the file named by
`NATIVE_DEGRADATION_IMPL`) and forwards three calls to it:

* `study_region(x, fov)`: native fundus mask (`get_mask_BZ`) of the clean image united with the study field of view;
* `sample_parameters(u_ref, region, seed)`: one draw of all degradation parameters (same ranges and call order as
  `degrad_de.py`, `numpy.random.default_rng(seed)`), including the image-dependent constants of the source taken
  from the unmodified image, so the same draw is applied at every lesion-contrast setting;
* `native_condition(x, region, params, severity)`: apply the frozen draw (severity 0 none, 1 blur, 2 illumination
  and blur, 3 illumination, spots and blur) in float64 on [0, 1] without uint8/JPEG rounding, mask, and map to
  [-1, 1].

The exact contract is in the docstring of `src/analysis/native_degradation.py`. Without the file, the LED
native-input scripts stop with an ImportError that explains this; `python scripts/run_led_native.py selftest`
checks an implementation (determinism, native range, no change outside the dilated lesion).

## LED

The LED checkout is used unmodified: the adapter (`src/analysis/diffusion_baselines.py`, class `LED`)
imports `led/models/unet.py` and `led/models/default_config.yaml`; `scripts/run_led_native.py`
also compares the adapter once against LED's own `LEDPipeline` (parity check). See THIRD_PARTY_NOTICES.md.
