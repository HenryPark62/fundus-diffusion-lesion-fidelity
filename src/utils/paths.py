"""Locations of external data, third-party code and private weights.

Every path that was machine-specific in the original experiment scripts is read
from here. Each location can be set with the environment variable of the same
name; otherwise it defaults to a folder under the repository root (see README,
"Expected layout"). Experiment outputs are always written to ``<repo>/outputs``
(make it a symbolic link if it should live on another disk).
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


DATA_ROOT = _path('DATA_ROOT', REPO_ROOT / 'data')

# APTOS 2019 Blindness Detection (Kaggle competition archive, extracted):
# train.csv, test.csv, train_images/*.png, _audit/ (written by prepare_official_aptos_archive.py)
APTOS_DIR = _path('APTOS_DIR', DATA_ROOT / 'APTOS2019')

# IDRiD "A. Segmentation" release (official folder names, see configs/data/idrid.yaml)
IDRID_SEG_DIR = _path('IDRID_SEG_DIR', DATA_ROOT / 'IDRiD' / 'A. Segmentation')

# Official DDR archive as split ZIP parts DDR-dataset.zip.001, .002, ... (read without extraction)
DDR_ARCHIVE_DIR = _path('DDR_ARCHIVE_DIR', DATA_ROOT / 'DDR_official' / 'archives')

# DDR lesion-segmentation images, images/{train,val,test}/*.jpg (383/149/225 images).
# Used only as part of the protected set when APTOS images near-duplicate to evaluation images are excluded.
DDR_LESION_DIR = _path('DDR_LESION_DIR', DATA_ROOT / 'DDR')

# DDR grading images and DR_grading.csv; used only by the own prepare/train modes of
# scripts/train_ddr_image_only.py (an earlier experiment that is not part of the paper).
DDR_GRADING_DIR = _path('DDR_GRADING_DIR', DATA_ROOT / 'DDR_grading')

# Third-party code and weights (not redistributed here; see third_party/README.md)
THIRD_PARTY = _path('THIRD_PARTY_DIR', REPO_ROOT / 'third_party')
LED_REPO = _path('LED_REPO', THIRD_PARTY / 'LED')
LED_CKPT = _path('LED_CKPT', THIRD_PARTY / 'led.bin')
SHEN_DEGRADATION_DIR = _path('SHEN_DEGRADATION_DIR', THIRD_PARTY / 'RetinalLDM' / 'degradation_code')
# User-provided implementation of the Shen et al. degradation model (interface: src/analysis/native_degradation.py)
NATIVE_DEGRADATION_IMPL = _path('NATIVE_DEGRADATION_IMPL', THIRD_PARTY / 'native_degradation_impl.py')

# Automated grader for the exploratory grading proxy. The authors' in-house weights are not
# released; any 5-class torchvision ConvNeXt-Tiny state dict stored as {'model': {'model.<key>': tensor}} loads.
GRADER_CKPT = _path('GRADER_CKPT', REPO_ROOT / 'private' / 'grader' / 'best.pt')
# Optional: the grader's own saved IDRiD predictions (CSV with image_id, prediction, prob_0..prob_4),
# used only by the grader fidelity self-test.
GRADER_PREDICTIONS_CSV = _path('GRADER_PREDICTIONS_CSV', REPO_ROOT / 'private' / 'grader' / 'idrid_predictions.csv')
# Optional: grader data folder with APTOS/train_1.csv and APTOS/valid.csv (the grader's own split, for the
# pHash overlap check) and IDRiD/Imagenes/*.jpg (IDRiD disease-grading images, for the self-test).
GRADER_DATA_DIR = _path('GRADER_DATA_DIR', REPO_ROOT / 'private' / 'grader' / 'data')

# Figures and tables made by paper/
FIGURE_DIR = _path('FIGURE_DIR', REPO_ROOT / 'paper' / 'figures' / 'out')
TABLE_DIR = _path('TABLE_DIR', REPO_ROOT / 'paper' / 'tables_generated')


def digest_if_exists(path, digest):
    """Hash of an optional protocol document (None when it is not present)."""
    path = Path(path)
    return digest(path) if path.exists() else None
