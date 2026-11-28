"""Global (whole-image) reconstruction quality metrics.

These characterize Q_global(t) in the study's core empirical signature: they
should remain relatively high/stable even as corruption increases, in
contrast to the lesion-level metrics in ``lesion_metrics.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from skimage.metrics import structural_similarity as ssim_fn

from src.metrics.registry import Registry
from src.utils.checks import check_finite

GLOBAL_METRICS = Registry["GlobalMetric"]("global metric")


class GlobalMetric(ABC):
    name: str

    @abstractmethod
    def compute(self, pred: np.ndarray, target: np.ndarray) -> float:
        """Compute the metric between a reconstructed image ``pred`` and the
        original (pre-corruption) image ``target``, both (H, W, C) float
        arrays in the same value range."""


@GLOBAL_METRICS.register("mse")
class MSE(GlobalMetric):
    name = "mse"

    def compute(self, pred: np.ndarray, target: np.ndarray) -> float:
        check_finite(pred, "pred"); check_finite(target, "target")
        return float(np.mean((pred - target) ** 2))


@GLOBAL_METRICS.register("psnr")
class PSNR(GlobalMetric):
    name = "psnr"

    def __init__(self, data_range: float = 2.0):
        """``data_range`` should match the pipeline's normalization range
        (default 2.0 for [-1, 1] images)."""
        self.data_range = data_range

    def compute(self, pred: np.ndarray, target: np.ndarray) -> float:
        check_finite(pred, "pred"); check_finite(target, "target")
        mse = float(np.mean((pred - target) ** 2))
        if mse == 0:
            return float("inf")
        return 20 * np.log10(self.data_range) - 10 * np.log10(mse)


@GLOBAL_METRICS.register("ssim")
class SSIM(GlobalMetric):
    name = "ssim"

    def __init__(self, data_range: float = 2.0):
        self.data_range = data_range

    def compute(self, pred: np.ndarray, target: np.ndarray) -> float:
        check_finite(pred, "pred"); check_finite(target, "target")
        channel_axis = -1 if pred.ndim == 3 else None
        return float(ssim_fn(target, pred, data_range=self.data_range, channel_axis=channel_axis))
