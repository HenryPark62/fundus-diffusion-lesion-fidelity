from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.analysis.schema import LesionType, SplitName
from src.data.idrid_dataset import (
    IDRiDDataset,
    discover_images,
    discover_mask,
    load_mask_array,
)
from src.utils.exceptions import DataCorruptionError, MissingDatasetError

SPLIT_DIR = {SplitName.TRAIN: "a. Training Set", SplitName.TEST: "b. Testing Set"}
LESION_DIR = {LesionType.MICROANEURYSMS: "1. Microaneurysms"}


def _write_image(path: Path, size=(32, 24)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size[1], size[0], 3), 128, dtype=np.uint8)).save(path, "JPEG")


def _write_mask(path: Path, size=(32, 24), lesion_pixels: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    if lesion_pixels:
        arr[2:4, 2:4] = 1
    Image.fromarray(arr, mode="L").save(path, "TIFF")


def _build_fake_idrid(root: Path, ids=(1, 2, 3), split: SplitName = SplitName.TRAIN, with_masks=True, empty_mask_ids=()):
    img_dir = root / "1. Original Images" / SPLIT_DIR[split]
    mask_dir = root / "2. All Segmentation Groundtruths" / SPLIT_DIR[split] / LESION_DIR[LesionType.MICROANEURYSMS]
    for i in ids:
        _write_image(img_dir / f"IDRiD_{i:02d}.jpg")
        if with_masks:
            _write_mask(mask_dir / f"IDRiD_{i:02d}_MA.tif", lesion_pixels=i not in empty_mask_ids)
    return root


def test_discover_images_finds_expected_files(tmp_path):
    _build_fake_idrid(tmp_path, ids=(1, 2, 3))
    result = discover_images(tmp_path, SplitName.TRAIN)
    assert {r.numeric_id for r in result.records} == {1, 2, 3}
    assert result.unexpected_files == ()
    assert result.duplicate_ids == {}


def test_discover_images_reports_unexpected_files_without_dropping_valid_ones(tmp_path):
    _build_fake_idrid(tmp_path, ids=(1,))
    stray = tmp_path / "1. Original Images" / "a. Training Set" / "Thumbs.db"
    stray.write_text("not an image")
    result = discover_images(tmp_path, SplitName.TRAIN)
    assert len(result.records) == 1
    assert str(stray) in result.unexpected_files


def test_discover_images_reports_duplicate_ids(tmp_path):
    img_dir = tmp_path / "1. Original Images" / "a. Training Set"
    _write_image(img_dir / "IDRiD_01.jpg")
    _write_image(img_dir / "IDRiD_001.jpg")  # same numeric id, different padding
    result = discover_images(tmp_path, SplitName.TRAIN)
    assert 1 in result.duplicate_ids
    assert len(result.duplicate_ids[1]) == 2
    assert result.records == ()  # the ambiguous id is excluded from usable records


def test_discover_images_raises_when_split_dir_missing(tmp_path):
    with pytest.raises(MissingDatasetError):
        discover_images(tmp_path, SplitName.TRAIN)


def test_discover_mask_finds_matching_file(tmp_path):
    _build_fake_idrid(tmp_path, ids=(1,))
    mask_path = discover_mask(tmp_path, SplitName.TRAIN, LesionType.MICROANEURYSMS, 1)
    assert mask_path is not None
    assert mask_path.name == "IDRiD_01_MA.tif"


def test_discover_mask_returns_none_when_absent(tmp_path):
    _build_fake_idrid(tmp_path, ids=(1,), with_masks=False)
    mask_path = discover_mask(tmp_path, SplitName.TRAIN, LesionType.MICROANEURYSMS, 1)
    assert mask_path is None


def test_load_mask_array_is_strictly_binary(tmp_path):
    _build_fake_idrid(tmp_path, ids=(1,))
    mask_path = discover_mask(tmp_path, SplitName.TRAIN, LesionType.MICROANEURYSMS, 1)
    mask = load_mask_array(mask_path)
    assert set(np.unique(mask).tolist()) <= {0, 1}
    assert mask.sum() > 0


def test_idrid_dataset_loads_samples_with_masks(tmp_path):
    _build_fake_idrid(tmp_path, ids=(1, 2), split=SplitName.TRAIN)
    dataset = IDRiDDataset(tmp_path, split=SplitName.TRAIN, lesion_types=(LesionType.MICROANEURYSMS,))
    assert len(dataset) == 2
    sample = dataset[0]
    assert sample.image.shape[2] == 3
    assert LesionType.MICROANEURYSMS in sample.lesion_masks


def test_idrid_dataset_handles_missing_mask_gracefully(tmp_path):
    _build_fake_idrid(tmp_path, ids=(1,), with_masks=False)
    dataset = IDRiDDataset(tmp_path, split=SplitName.TRAIN)
    sample = dataset[0]
    assert LesionType.MICROANEURYSMS not in sample.lesion_masks


def test_idrid_dataset_raises_on_duplicate_ids(tmp_path):
    img_dir = tmp_path / "1. Original Images" / "a. Training Set"
    _write_image(img_dir / "IDRiD_01.jpg")
    _write_image(img_dir / "IDRiD_001.jpg")
    with pytest.raises(DataCorruptionError):
        IDRiDDataset(tmp_path, split=SplitName.TRAIN)


def test_idrid_dataset_raises_on_missing_root(tmp_path):
    with pytest.raises(MissingDatasetError):
        IDRiDDataset(tmp_path / "does_not_exist", split=SplitName.TRAIN)


def test_train_and_test_splits_are_independent(tmp_path):
    _build_fake_idrid(tmp_path, ids=(1, 2), split=SplitName.TRAIN)
    _build_fake_idrid(tmp_path, ids=(55, 56), split=SplitName.TEST)
    train_ds = IDRiDDataset(tmp_path, split=SplitName.TRAIN)
    test_ds = IDRiDDataset(tmp_path, split=SplitName.TEST)
    assert set(train_ds.image_ids()).isdisjoint(test_ds.image_ids())
