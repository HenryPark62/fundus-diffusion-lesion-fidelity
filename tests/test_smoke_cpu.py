"""CPU smoke test of the released model, schedule, samplers and measures (no data, no GPU).

    python -m pytest tests/test_smoke_cpu.py -q
"""
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from src.analysis.counterfactual import construct_counterfactual  # noqa: E402
from src.diffusion.base_sampler import corrupt  # noqa: E402
from src.diffusion.ddim import DDIMSampler  # noqa: E402
from src.diffusion.ddpm import DDPMSampler  # noqa: E402
from src.diffusion.model_wrapper import IdentityDenoiser, NetworkDenoiser  # noqa: E402
from src.diffusion.schedules import build_schedule  # noqa: E402
from src.diffusion.unet import UNet, UNetConfig, count_parameters  # noqa: E402
from src.metrics.robust_contrast import MedianDifferenceContrast, local_ring  # noqa: E402

PAPER = dict(image_size=512, channel_multipliers=(1, 2, 4), num_res_blocks=2, attention_resolutions=(128,),
             dropout=0.1, num_groups=32)


def schedule():
    return build_schedule('linear', num_timesteps=1000, beta_start=1e-4, beta_end=2e-2)


@pytest.mark.parametrize('width,emb,count', [(32, 128, 3_952_835), (64, 128, 15_741_315)])
def test_paper_parameter_counts(width, emb, count):
    # A32 / A64 as trained (configs/training/*_resolved_config.json); instantiation only, no forward pass.
    assert count_parameters(UNet(UNetConfig(base_channels=width, time_embedding_dim=emb, **PAPER))) == count


def test_resolved_configs_match_paper_architecture():
    import json
    for name, width in [('A32', 32), ('A64', 64)]:
        cfg = json.loads((ROOT / f'configs/training/{name}_resolved_config.json').read_text(encoding='utf-8'))['model']
        expected = asdict(UNetConfig(base_channels=width, time_embedding_dim=128, **PAPER))
        assert {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items()} == expected


def test_tiny_unet_forward_and_samplers():
    torch.manual_seed(0)
    net = UNet(UNetConfig(image_size=32, base_channels=32, channel_multipliers=(1, 2), num_res_blocks=1,
                          attention_resolutions=(16,), time_embedding_dim=32, dropout=0.1)).eval()
    x0 = torch.rand(1, 3, 32, 32) * 2 - 1
    with torch.inference_mode():
        eps = net(x0, torch.tensor([10]))
    assert eps.shape == x0.shape and torch.isfinite(eps).all()

    s = schedule()
    q = corrupt(x0, 77, s, seed=123)
    assert torch.equal(q.noise, corrupt(x0 + 0.5, 77, s, seed=123).noise)  # common random numbers across inputs
    abar = float(s.alphas_cumprod()[77])
    assert torch.allclose(q.x_t, abar ** 0.5 * x0 + (1 - abar) ** 0.5 * q.noise, atol=1e-6)

    den = NetworkDenoiser(net, 'tiny-test')
    for sampler in [DDPMSampler(s, den), DDIMSampler(s, den, eta=0.0), DDIMSampler(s, den, eta=1.0)]:
        with torch.inference_mode():
            y1 = sampler.reverse(q.x_t, 77, seed=20000000, num_steps=5).x_0_hat
            y2 = sampler.reverse(q.x_t, 77, seed=20000000, num_steps=5).x_0_hat
        assert y1.shape == x0.shape and torch.isfinite(y1).all() and torch.equal(y1, y2)

    with torch.inference_mode():
        d0a = DDIMSampler(s, den, eta=0.0).reverse(q.x_t, 77, seed=1, num_steps=5).x_0_hat
        d0b = DDIMSampler(s, den, eta=0.0).reverse(q.x_t, 77, seed=2, num_steps=5).x_0_hat
        pa = DDPMSampler(s, den).reverse(q.x_t, 77, seed=1, num_steps=5).x_0_hat
        pb = DDPMSampler(s, den).reverse(q.x_t, 77, seed=2, num_steps=5).x_0_hat
    assert torch.equal(d0a, d0b)          # eta = 0 is deterministic
    assert not torch.equal(pa, pb)        # DDPM depends on the reverse seed


def test_identity_denoiser_t0_is_seed_independent():
    s = schedule()
    z = corrupt(torch.zeros(1, 3, 8, 8), 0, s, seed=5).x_t
    for sampler in [DDPMSampler(s, IdentityDenoiser()), DDIMSampler(s, IdentityDenoiser(), eta=1.0)]:
        assert torch.equal(sampler.reverse(z, 0, 1, 1).x_0_hat, sampler.reverse(z, 0, 2, 1).x_0_hat)


def test_counterfactual_and_contrast_measures():
    from analyze_main_evaluation import contrast_stats
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(0, 0.05, (64, 64, 3)), -1, 1).astype(np.float32)
    yy, xx = np.ogrid[:64, :64]
    mask = (yy - 32) ** 2 + (xx - 32) ** 2 <= 16
    img[mask] += 0.4
    metric = MedianDifferenceContrast(ring_dilation_px=6)
    same, _ = construct_counterfactual(img, mask, 1.0, ring_dilation_px=6, blend_width_px=2)
    assert np.max(np.abs(same - img)) <= 1e-6                      # identity at lambda = 1
    cs = [metric.compute(construct_counterfactual(img, mask, lam, ring_dilation_px=6, blend_width_px=2)[0], mask)
          for lam in (0.5, 1.0, 1.5)]
    assert cs[0] < cs[1] < cs[2]
    ring = local_ring(mask, 6)
    assert not (ring & mask).any() and ring.sum() > 0
    out = np.array(cs)[:, None] * np.array([0.2, 0.25, 0.3])[None, :]   # three seeds with slopes 0.2, 0.25, 0.3
    st = contrast_stats(cs, out)
    assert st['S'] == pytest.approx(0.25) and st['Udiff'] == pytest.approx(np.std([0.2, 0.25, 0.3], ddof=1))


def test_paths_module_has_no_machine_specific_defaults():
    from src.utils import paths
    for name in ['APTOS_DIR', 'IDRID_SEG_DIR', 'DDR_ARCHIVE_DIR', 'DDR_LESION_DIR', 'LED_REPO', 'LED_CKPT', 'GRADER_CKPT']:
        value = getattr(paths, name)
        assert isinstance(value, Path)


def test_native_degradation_operator_on_synthetic_image():
    # The degradation model is not distributed (no upstream licence); this check runs only when a
    # user-provided implementation exists (src/analysis/native_degradation.py, third_party/README.md).
    from src.analysis import native_degradation as nd
    if not nd.available():
        pytest.skip('fundus degradation implementation not provided (NATIVE_DEGRADATION_IMPL)')
    rng = np.random.default_rng(1)
    yy, xx = np.ogrid[:128, :128]
    disk = (yy - 64) ** 2 + (xx - 64) ** 2 <= 60 ** 2
    x = np.full((128, 128, 3), -1.0, np.float32)
    x[disk] = rng.uniform(-0.6, 0.6, (int(disk.sum()), 3))
    region = nd.study_region(x, disk)
    params = nd.sample_parameters((x.astype(np.float64) + 1) / 2, region, 7)
    assert params == nd.sample_parameters((x.astype(np.float64) + 1) / 2, region, 7)   # reproducible draw
    for severity in range(4):
        c = nd.native_condition(x, region, params, severity)
        assert c.dtype == np.float32 and c.min() >= -1 and c.max() <= 1
        assert np.array_equal(c, nd.native_condition(x, region, params, severity))


def test_native_degradation_missing_implementation_message(monkeypatch, tmp_path):
    from src.analysis import native_degradation as nd
    monkeypatch.setattr(nd, 'NATIVE_DEGRADATION_IMPL', tmp_path / 'absent.py')
    monkeypatch.setattr(nd, '_impl', None)
    with pytest.raises(ImportError, match='not distributed'):
        nd.native_condition(None, None, None, 0)
