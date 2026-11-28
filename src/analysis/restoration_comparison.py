"""External restoration adapters and paired, image-weighted inference.

Outputs are exploratory stress tests under the study's VP Gaussian noise,
not reproductions of the papers' native degradation benchmarks.
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F


def record_filename(image_id: str, lesion_id: str | None, lam: float,
                    t: int, forward_index: int, reverse_seed: int) -> str:
    unit = image_id if lesion_id is None else lesion_id
    return f'{unit}_l{lam}_t{t}_f{forward_index}_r{reverse_seed}.json'


def vp_to_awgn(x_t: torch.Tensor, alpha_bar: float) -> tuple[torch.Tensor, float]:
    if not 0 < alpha_bar <= 1:
        raise ValueError('alpha_bar must be in (0,1]')
    return x_t / np.sqrt(alpha_bar), float(np.sqrt((1-alpha_bar)/alpha_bar))


def resize_tensor(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False, antialias=True)


class ContextOT:
    stochastic = False
    native_size = 256

    def __init__(self, repo: Path, checkpoint: Path, device: str):
        # The upstream checkpoint serializes nn.Modules. Restrict unpickling to
        # the inspected architecture and explicit torch.nn module classes.
        sys.path.insert(0, str(repo.resolve()))
        architecture = importlib.import_module('model.model')
        allowed_names = {
            '_NetG', '_NetD', 'Decoder', 'Encoder', 'CAB', 'EfficientCALayer',
            'DownSample', 'SkipUpSample', 'SAM',
        }
        allowed = []
        for name in torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint):
            module, _, attr = name.rpartition('.')
            if module == 'model.model' and attr in allowed_names:
                allowed.append(getattr(architecture, attr))
            elif module.startswith('torch.nn.modules.'):
                cls = getattr(importlib.import_module(module), attr)
                if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module):
                    raise ValueError(f'Unexpected checkpoint global: {name}')
                allowed.append(cls)
            else:
                raise ValueError(f'Unexpected checkpoint global: {name}')
        with torch.serialization.safe_globals(allowed):
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.net = architecture._NetG()
        self.net.load_state_dict(saved['model'].state_dict(), strict=True)
        self.net.to(device).eval()

    @torch.inference_mode()
    def __call__(self, x_t, alpha_bar, seed):
        image, _ = vp_to_awgn(x_t, alpha_bar)
        image = resize_tensor((image+1)/2, (256, 256))
        # The author's test.py clips the model output, not the input.
        output = self.net(image).clamp(0, 1)*2-1
        return resize_tensor(output, x_t.shape[-2:])


class CUNSB:
    stochastic = True
    native_size = 256

    def __init__(self, repo: Path, checkpoint: Path, device: str):
        # Load only architecture submodules; avoid training/loss dependencies
        # from upstream models/__init__.py. Architecture source stays unchanged.
        if 'models' in sys.modules:
            if Path(sys.modules['models'].__path__[0]).resolve() != (repo/'models').resolve():
                raise RuntimeError('An unrelated models package is already imported')
        else:
            package = types.ModuleType('models')
            package.__path__ = [str((repo/'models').resolve())]
            sys.modules['models'] = package
        architecture = importlib.import_module('models.DSCNet')
        self.net = architecture.DSCNet_pro(
            n_channels=3, n_classes=3, kernel_size=9, extend_scope=1.,
            if_offset=True, device=device, number=32, dim=1, n_blocks=9,
            padding_type='reflect', use_dropout=False,
        )
        self.net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        self.net.to(device).eval()
        self.device = torch.device(device)

    @torch.inference_mode()
    def sample_native(self, image, seed):
        # Mirrors upstream SBModel.forward test branch, including its unused
        # initial randint so the same seed has the same RNG consumption.
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            times = np.cumsum([0]+[1/(i+1) for i in range(4)])
            times = times/times[-1]
            times = .5*times[-1]+.5*times
            times = torch.tensor(np.concatenate([np.zeros(1), times]), dtype=torch.float32, device=image.device)
            torch.randint(5, size=[1]).to(image.device)
            for t in range(5):
                if t == 0:
                    state = image
                else:
                    delta = times[t]-times[t-1]
                    denom = times[-1]-times[t-1]
                    inter = (delta/denom).reshape(-1,1,1,1)
                    scale = (delta*(1-delta/denom)).reshape(-1,1,1,1)
                    state = (1-inter)*state + inter*pred + (scale*.01).sqrt()*torch.randn_like(state)
                time_idx = torch.full((image.shape[0],), t, dtype=torch.long, device=image.device)
                # Upstream draws z on CPU and then transfers it to CUDA.
                # Drawing it directly on CUDA changes both random streams.
                z = torch.randn((image.shape[0],256)).to(image.device)
                pred = self.net(state, time_idx, z)
            return pred

    @torch.inference_mode()
    def __call__(self, x_t, alpha_bar, seed):
        image, _ = vp_to_awgn(x_t, alpha_bar)
        output = self.sample_native(resize_tensor(image, (256,256)), seed)
        return resize_tensor(output, x_t.shape[-2:])


class BM3D:
    stochastic = False
    native_size = 512

    @torch.inference_mode()
    def __call__(self, x_t, alpha_bar, seed):
        from bm3d import bm3d_rgb
        image, sigma = vp_to_awgn(x_t, alpha_bar)
        array = ((image[0].permute(1,2,0).cpu().numpy()+1)/2).astype(np.float64)
        out = bm3d_rgb(array, sigma_psd=sigma/2)
        return torch.as_tensor(out*2-1, dtype=x_t.dtype, device=x_t.device).permute(2,0,1)[None]


class RescaledInput:
    """Noise-passing control, not a restoration method."""
    stochastic = False
    native_size = 512

    def __call__(self, x_t, alpha_bar, seed):
        return vp_to_awgn(x_t, alpha_bar)[0]


def paired_image_ci(frame: pd.DataFrame, value: str, method: str, reference: str,
                    n_bootstrap: int = 2000, seed: int = 20261020) -> dict:
    """First average repeated observations within each image; then pair images.

    Caller must supply the same prespecified condition cohort on both sides.
    Missing pairs are an error, never dropped to improve apparent performance.
    """
    selected = frame[frame.method.isin([method, reference])]
    if method == reference:
        raise ValueError('Choose different methods')
    per_image = selected.groupby(['image_id','method'])[value].mean().unstack('method')
    if method not in per_image or reference not in per_image or per_image.isna().any().any():
        raise ValueError('Incomplete paired image cohort')
    delta = (per_image[method]-per_image[reference]).to_numpy()
    if len(delta) < 2 or not np.isfinite(delta).all():
        raise ValueError('At least two finite image pairs are required')
    rng = np.random.default_rng(seed)
    boot = delta[rng.integers(len(delta),size=(n_bootstrap,len(delta)))].mean(axis=1)
    return dict(method=method, reference=reference, metric=value, n_images=len(delta),
                mean_difference=float(delta.mean()), ci_low=float(np.quantile(boot,.025)),
                ci_high=float(np.quantile(boot,.975)), n_bootstrap=n_bootstrap)
