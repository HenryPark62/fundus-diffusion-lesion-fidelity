from pathlib import Path

import numpy as np
from PIL import Image

from src.analysis.schema import SplitName
from src.data.idrid_manifest import (
    assign_train_val_split,
    build_manifest_row,
    build_qc_report,
    discover_split,
    generate_qc_figures,
)
from src.data.preprocessing import PreprocessingConfig

SPLIT_DIR = {SplitName.TRAIN: "a. Training Set", SplitName.TEST: "b. Testing Set"}
MA_DIR = "1. Microaneurysms"


def _write_image(path: Path, size=(64, 48), fill=180) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size[1], size[0], 3), fill, dtype=np.uint8)).save(path, "JPEG")


def _write_mask(path: Path, size=(64, 48), lesion_pixels: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    if lesion_pixels:
        arr[5:8, 5:8] = 1
    Image.fromarray(arr, mode="L").save(path, "TIFF")


def _image_dir(root, split):
    return root / "1. Original Images" / SPLIT_DIR[split]


def _mask_dir(root, split):
    return root / "2. All Segmentation Groundtruths" / SPLIT_DIR[split] / MA_DIR


def test_manifest_row_valid_case(tmp_path):
    _write_image(_image_dir(tmp_path, SplitName.TRAIN) / "IDRiD_01.jpg")
    _write_mask(_mask_dir(tmp_path, SplitName.TRAIN) / "IDRiD_01_MA.tif")

    report = discover_split(tmp_path, SplitName.TRAIN)
    row = build_manifest_row(tmp_path, report.records[0], "train", PreprocessingConfig(image_size=32))

    assert row.is_valid
    assert row.has_ma_mask
    assert row.mask_empty is False
    assert row.lesion_pixel_count == 9  # 3x3 block
    assert row.processed_width == 32 and row.processed_height == 32
    assert row.issues == ""


def test_manifest_row_missing_mask(tmp_path):
    _write_image(_image_dir(tmp_path, SplitName.TRAIN) / "IDRiD_01.jpg")
    report = discover_split(tmp_path, SplitName.TRAIN)
    row = build_manifest_row(tmp_path, report.records[0], "train", PreprocessingConfig(image_size=32))

    assert not row.is_valid
    assert not row.has_ma_mask
    assert "missing_mask" in row.issues


def test_manifest_row_empty_mask_is_valid_but_flagged(tmp_path):
    _write_image(_image_dir(tmp_path, SplitName.TRAIN) / "IDRiD_01.jpg")
    _write_mask(_mask_dir(tmp_path, SplitName.TRAIN) / "IDRiD_01_MA.tif", lesion_pixels=False)
    report = discover_split(tmp_path, SplitName.TRAIN)
    row = build_manifest_row(tmp_path, report.records[0], "train", PreprocessingConfig(image_size=32))

    assert row.is_valid  # a genuinely MA-negative image is a valid record
    assert row.mask_empty is True
    assert row.lesion_pixel_count == 0
    assert "empty_mask" in row.issues


def test_manifest_row_dimension_mismatch(tmp_path):
    _write_image(_image_dir(tmp_path, SplitName.TRAIN) / "IDRiD_01.jpg", size=(64, 48))
    _write_mask(_mask_dir(tmp_path, SplitName.TRAIN) / "IDRiD_01_MA.tif", size=(32, 24))
    report = discover_split(tmp_path, SplitName.TRAIN)
    row = build_manifest_row(tmp_path, report.records[0], "train", PreprocessingConfig(image_size=32))

    assert not row.is_valid
    assert "dimension_mismatch" in row.issues


def test_manifest_row_unreadable_image(tmp_path):
    bad_path = _image_dir(tmp_path, SplitName.TRAIN) / "IDRiD_01.jpg"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_bytes(b"not a real jpeg")
    report = discover_split(tmp_path, SplitName.TRAIN)
    row = build_manifest_row(tmp_path, report.records[0], "train", PreprocessingConfig(image_size=32))

    assert not row.is_valid
    assert "unreadable_image" in row.issues


def test_assign_train_val_split_is_deterministic():
    ids = [f"IDRiD_{i:02d}" for i in range(1, 21)]
    a = assign_train_val_split(ids, val_fraction=0.2, seed=42)
    b = assign_train_val_split(ids, val_fraction=0.2, seed=42)
    assert a == b


def test_assign_train_val_split_partitions_without_overlap():
    ids = [f"IDRiD_{i:02d}" for i in range(1, 21)]
    labels = assign_train_val_split(ids, val_fraction=0.25, seed=1)
    assert set(labels) == set(ids)
    val_ids = {i for i, s in labels.items() if s == "val"}
    train_ids = {i for i, s in labels.items() if s == "train"}
    assert val_ids.isdisjoint(train_ids)
    assert len(val_ids) == round(20 * 0.25)


def test_assign_train_val_split_different_seed_changes_assignment():
    ids = [f"IDRiD_{i:02d}" for i in range(1, 21)]
    a = assign_train_val_split(ids, val_fraction=0.3, seed=1)
    b = assign_train_val_split(ids, val_fraction=0.3, seed=2)
    assert a != b


def test_build_qc_report_counts_match_rows(tmp_path):
    _write_image(_image_dir(tmp_path, SplitName.TRAIN) / "IDRiD_01.jpg")
    _write_mask(_mask_dir(tmp_path, SplitName.TRAIN) / "IDRiD_01_MA.tif", lesion_pixels=True)
    _write_image(_image_dir(tmp_path, SplitName.TRAIN) / "IDRiD_02.jpg")
    _write_mask(_mask_dir(tmp_path, SplitName.TRAIN) / "IDRiD_02_MA.tif", lesion_pixels=False)
    _write_image(_image_dir(tmp_path, SplitName.TRAIN) / "IDRiD_03.jpg")
    # id 3 has no mask at all -> missing_mask

    report = discover_split(tmp_path, SplitName.TRAIN)
    config = PreprocessingConfig(image_size=32)
    rows = [build_manifest_row(tmp_path, r, "train", config) for r in report.records]

    qc = build_qc_report(rows, discovery={"train": report}, config=config, seed=1, val_fraction=0.2)
    assert qc["counts"]["total_images_discovered"] == 3
    assert qc["counts"]["images_with_MA"] == 1
    assert qc["counts"]["images_without_MA"] == 1
    assert qc["counts"]["missing_masks"] == 1
    assert qc["counts"]["valid_images"] == 2
    assert len(qc["invalid_cases"]) == 1


def test_generate_qc_figures_writes_expected_number_of_files(tmp_path):
    for i in (1, 2, 3):
        _write_image(_image_dir(tmp_path, SplitName.TRAIN) / f"IDRiD_{i:02d}.jpg")
        _write_mask(_mask_dir(tmp_path, SplitName.TRAIN) / f"IDRiD_{i:02d}_MA.tif", lesion_pixels=True)

    report = discover_split(tmp_path, SplitName.TRAIN)
    config = PreprocessingConfig(image_size=32)
    rows = [build_manifest_row(tmp_path, r, "train", config) for r in report.records]

    out_dir = tmp_path / "figures"
    paths = generate_qc_figures(rows, out_dir, seed=0, n_examples=2)
    assert len(paths) == 2
    assert all(p.exists() for p in paths)


def test_generate_qc_figures_is_reproducible_given_same_seed(tmp_path):
    for i in (1, 2, 3, 4):
        _write_image(_image_dir(tmp_path, SplitName.TRAIN) / f"IDRiD_{i:02d}.jpg")
        _write_mask(_mask_dir(tmp_path, SplitName.TRAIN) / f"IDRiD_{i:02d}_MA.tif", lesion_pixels=True)

    report = discover_split(tmp_path, SplitName.TRAIN)
    config = PreprocessingConfig(image_size=32)
    rows = [build_manifest_row(tmp_path, r, "train", config) for r in report.records]

    paths_a = generate_qc_figures(rows, tmp_path / "figs_a", seed=7, n_examples=2)
    paths_b = generate_qc_figures(rows, tmp_path / "figs_b", seed=7, n_examples=2)
    assert [p.name for p in paths_a] == [p.name for p in paths_b]
