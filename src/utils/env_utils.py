"""Runtime environment capture for reproducibility metadata.

Records interpreter, key library versions, and hardware so that a result can
be traced back to the software/hardware stack that produced it, independent
of the git commit (which only captures our own code).
"""

from __future__ import annotations

import platform
import sys
from importlib import metadata as importlib_metadata

import torch

_TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-image",
    "scikit-learn",
    "opencv-python",
    "Pillow",
    "pydantic",
    "PyYAML",
)


def _package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def capture_environment() -> dict:
    """Return a JSON-serializable snapshot of the runtime environment."""
    cuda_available = torch.cuda.is_available()
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda if cuda_available else None,
        "cudnn_version": torch.backends.cudnn.version() if cuda_available else None,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "gpu_count": torch.cuda.device_count() if cuda_available else 0,
        "package_versions": {pkg: _package_version(pkg) for pkg in _TRACKED_PACKAGES},
    }
