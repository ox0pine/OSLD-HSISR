from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from src.data.datasets import build_dataset
from src.data.preprocessing import (
    DATASET_SPECS,
    BenchmarkDatasetSpec,
    bicubic_resize,
    extract_patch_coordinates,
    make_multiscale_record,
    partition_hsi_cube,
    prepare_benchmark_dataset,
    resolve_dataset_spec,
)


def test_resolve_dataset_spec_aliases() -> None:
    assert resolve_dataset_spec("chikusei").name == "Chikusei"
    assert resolve_dataset_spec("Houston2018").expected_bands == 50
    assert resolve_dataset_spec("pavia_centre").test_region == "left_strip"
    with pytest.raises(ValueError):
        resolve_dataset_spec("unknown_dataset")


def test_bicubic_resize_preserves_constant_and_shapes() -> None:
    img = np.full((64, 64, 8), 0.42, dtype=np.float32)
    record = make_multiscale_record(img)
    assert set(record.keys()) == {"hr", "lrx4", "lrx8"}
    assert record["hr"].shape == (64, 64, 8)
    assert record["lrx4"].shape == (16, 16, 8)
    assert record["lrx8"].shape == (8, 8, 8)
    for arr in record.values():
        assert arr.dtype == np.float32
        assert np.allclose(arr, 0.42, atol=1e-5)

    out = bicubic_resize(img, (16, 32))
    assert out.shape == (16, 32, 8)


def test_partition_top_grid_and_left_strip() -> None:
    rng = np.random.default_rng(0)
    top_spec = BenchmarkDatasetSpec(
        name="TopToy",
        patch_prefix="TopToy",
        expected_bands=6,
        default_keys=("img",),
        valid_crop=(2, 66, 4, 68),
        test_region="top_grid",
        test_crop_size=16,
        test_rows=2,
        test_cols=4,
    )
    raw = rng.random((70, 72, 6), dtype=np.float32) * 100.0
    test_crops, train_region = partition_hsi_cube(raw, top_spec)
    assert len(test_crops) == 8
    assert all(c.shape == (16, 16, 6) for c in test_crops)
    assert train_region.shape == (32, 64, 6)
    assert np.isclose(max(c.max() for c in test_crops + [train_region]), 1.0, atol=1e-6)

    left_spec = BenchmarkDatasetSpec(
        name="LeftToy",
        patch_prefix="LeftToy",
        expected_bands=6,
        default_keys=("img",),
        valid_crop=None,
        test_region="left_strip",
        test_crop_size=16,
        test_rows=4,
        test_cols=1,
    )
    raw_left = rng.random((64, 80, 6), dtype=np.float32) * 50.0
    test_crops_l, train_region_l = partition_hsi_cube(raw_left, left_spec)
    assert len(test_crops_l) == 4
    assert all(c.shape == (16, 16, 6) for c in test_crops_l)
    assert train_region_l.shape == (64, 64, 6)


def test_prepare_benchmark_dataset_roundtrip_with_patch_hsi_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    toy_spec = BenchmarkDatasetSpec(
        name="ToyHSI",
        patch_prefix="Toy",
        expected_bands=10,
        default_keys=("toy_cube",),
        valid_crop=None,
        test_region="left_strip",
        test_crop_size=32,
        test_rows=2,
        test_cols=1,
        patch_size=32,
        stride=16,
        val_ratio=0.2,
    )
    monkeypatch.setitem(DATASET_SPECS, "ToyHSI", toy_spec)

    rng = np.random.default_rng(7)
    raw_cube = (rng.random((64, 96, 10), dtype=np.float32) + 0.1) * 500.0
    raw_path = tmp_path / "raw_toy.mat"
    savemat(raw_path, {"toy_cube": raw_cube})

    out_dir = tmp_path / "dataset" / "ToyHSI"
    summary = prepare_benchmark_dataset("ToyHSI", raw_path, out_dir, seed=42)

    expected_coords = extract_patch_coordinates(64, 64, patch_size=32, stride=16)
    assert len(expected_coords) == 9
    assert summary["test_crops"] == 2
    assert summary["val_patches"] == 1
    assert summary["train_patches"] == 8

    # Overwrite protection
    with pytest.raises(FileExistsError):
        prepare_benchmark_dataset("ToyHSI", raw_path, out_dir, seed=42, overwrite=False)

    # Round-trip load via PatchHSIDataset
    dataset = build_dataset(
        {
            "name": "ToyHSI",
            "type": "patch_hsi",
            "root": str(out_dir),
            "expected_bands": 10,
            "splits": {"train": "train", "val": "val", "test": "test"},
        }
    )
    train_records = dataset.iter_split("train")
    val_records = dataset.iter_split("val")
    test_records = dataset.iter_split("test")

    assert len(train_records) == 8
    assert len(val_records) == 1
    assert len(test_records) == 2
    assert train_records[0].hr.shape == (32, 32, 10)
    assert train_records[0].lrx4.shape == (8, 8, 10)
    assert test_records[0].hr.shape == (32, 32, 10)
    assert test_records[0].lrx8.shape == (4, 4, 10)
