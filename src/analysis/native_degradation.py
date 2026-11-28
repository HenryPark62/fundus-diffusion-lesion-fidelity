"""Interface to the fundus degradation model used for the LED native-input experiment.

The LED authors degraded their quantitative test sets with the fundus degradation model of Shen et al.
(IEEE TMI 2021). The published run used a float64 re-implementation of that model, written from the copy
in ``degradation_code/`` of the RetinalLDM repository
(https://github.com/BingyuYang/Retinal-Image-Enhancement-with-LDM, commit 37b1964). That repository has no
licence file, so the re-implementation is not distributed here. To run the LED native-input scripts, obtain
the upstream code (third_party/README.md) and provide a module at ``NATIVE_DEGRADATION_IMPL``
(default ``third_party/native_degradation_impl.py``) with the three functions below; this module then
forwards every call to it.

Required interface (x: HWC float32 image in [-1, 1]; fov: boolean field-of-view mask):

``study_region(x, fov) -> bool mask``
    The native fundus mask (``get_mask_BZ`` of ``utils_de.py``) of the clean lambda = 1 image, united with
    ``fov``.
``sample_parameters(u_ref, region, seed) -> dict``
    One parameter draw of ``DE_COLOR``, ``DE_HALO``, ``DE_HOLE``, ``DE_SPOT`` and ``DE_BLUR`` of
    ``degrad_de.py`` (same ranges, same call order), drawn with ``numpy.random.default_rng(seed)`` from the
    clean image ``u_ref`` (HWC in [0, 1]). The image-dependent constants of the source (grey mean used by the
    contrast change, image mean used by the halo, mean field-of-view colour used by the hole) are also taken
    from ``u_ref`` and stored in the dict, so that one draw can be applied unchanged to every contrast setting.
``native_condition(x, region, params, severity) -> HWC float32 in [-1, 1]``
    Apply the frozen draw in float64 on [0, 1] without the source's uint8/JPEG round trip, in the source order,
    for the nested severities of ``SEVERITY_TYPES`` (0: none; 1: blur; 2: colour, halo and hole, then blur;
    3: as 2 plus spots before the blur), multiply by ``region`` and map to LED's range by (u - 0.5) / 0.5.
    ``params`` may be None for severity 0.

``scripts/run_led_native.py selftest`` checks determinism, the native range and that a lesion
contrast change alters nothing outside the dilated lesion (common random numbers), so an implementation can
be checked before use.
"""
from __future__ import annotations

import importlib.util

from src.utils.paths import NATIVE_DEGRADATION_IMPL

# Severity ladder of the experiment (nested, sharing one parameter draw); labels follow the source's type codes.
SEVERITY_TYPES = {0: 'none', 1: '100', 2: '101', 3: '111'}
_API = ('study_region', 'sample_parameters', 'native_condition')
_impl = None


def available() -> bool:
    return NATIVE_DEGRADATION_IMPL.exists()


def _load():
    global _impl
    if _impl is None:
        if not NATIVE_DEGRADATION_IMPL.exists():
            raise ImportError(
                f'Fundus degradation implementation not found at {NATIVE_DEGRADATION_IMPL}. It is not distributed '
                'with this code because its upstream source has no licence; see src/analysis/native_degradation.py '
                'and third_party/README.md for how to obtain the Shen et al. model and which functions to provide '
                '(set NATIVE_DEGRADATION_IMPL to use another location).')
        spec = importlib.util.spec_from_file_location('native_degradation_impl', NATIVE_DEGRADATION_IMPL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        missing = [name for name in _API if not callable(getattr(module, name, None))]
        if missing:
            raise ImportError(f'{NATIVE_DEGRADATION_IMPL} does not define {missing}')
        _impl = module
    return _impl


def study_region(x, fov):
    return _load().study_region(x, fov)


def sample_parameters(u_ref, region, seed):
    return _load().sample_parameters(u_ref, region, seed)


def native_condition(x, region, params, severity):
    return _load().native_condition(x, region, params, severity)
