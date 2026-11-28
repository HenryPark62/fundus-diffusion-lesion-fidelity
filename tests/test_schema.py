import pytest
from pydantic import ValidationError

from src.analysis.schema import DatasetName, LesionType, PerImageRecord, SamplerName, SplitName


def _make_record(**overrides) -> PerImageRecord:
    defaults = dict(
        run_id="test-run",
        image_id="IDRiD_001",
        patient_id="IDRiD_001",
        dataset=DatasetName.IDRID,
        split=SplitName.TEST,
        lesion_type=LesionType.MICROANEURYSMS,
        corruption_level=0.5,
        log_snr=-1.2,
        forward_noise_seed=1,
        reverse_sampling_seed=2,
        model="unet_v0",
        sampler=SamplerName.DDPM,
        checkpoint="ckpt_000",
        global_metrics={"psnr": 30.0},
        lesion_metrics={"lesion_region_psnr": 18.0},
        uncertainty_metrics={"pixel_variance": 0.01},
    )
    defaults.update(overrides)
    return PerImageRecord(**defaults)


def test_valid_record_constructs():
    record = _make_record()
    assert record.lesion_type == LesionType.MICROANEURYSMS


def test_record_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        _make_record(unexpected_field=123)


def test_record_allows_null_lesion_type_for_global_only_rows():
    record = _make_record(lesion_type=None, lesion_metrics={})
    assert record.lesion_type is None


def test_check_finite_metrics_raises_on_nan():
    record = _make_record(global_metrics={"psnr": float("nan")})
    with pytest.raises(ValueError):
        record.check_finite_metrics()


def test_check_finite_metrics_passes_on_clean_record():
    _make_record().check_finite_metrics()
