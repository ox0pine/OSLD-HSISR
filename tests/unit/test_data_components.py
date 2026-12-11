import numpy as np
import pytest
import torch

from src.data.augmentation import D4Augmentation, apply_d4_transform
from src.data.datasets import SampleRecord
from src.data.loaders import Phase1Dataset, Phase2Dataset, collate_phase2_batch
from src.data.splits import lr_key_from_scale, normalize_scale
from src.data.transforms import crop_aligned_pair, hwc_to_chw_tensor


def _record() -> SampleRecord:
    hr = np.arange(8 * 8 * 3, dtype=np.float32).reshape(8, 8, 3) / 100.0
    return SampleRecord(
        dataset="Toy",
        split="train",
        sample_id="toy_0",
        source_path="toy.mat",
        hr=hr,
        lrx4=hr[::4, ::4],
        lrx8=hr[:1, :1],
    )


def test_hwc_to_chw_tensor() -> None:
    tensor = hwc_to_chw_tensor(np.zeros((4, 5, 6), dtype=np.float32))
    assert tensor.shape == (6, 4, 5)
    assert tensor.dtype == torch.float32


def test_d4_virtual_augmentation_expands_phase1_dataset() -> None:
    dataset = Phase1Dataset([_record()], augmentation={"enabled": True, "mode": "virtual_d4"}, is_training=True)
    assert len(dataset) == 8
    assert dataset[0]["hr"].shape == (3, 8, 8)


def test_apply_d4_transform_preserves_shape() -> None:
    tensor = torch.arange(3 * 4 * 5, dtype=torch.float32).reshape(3, 4, 5)
    assert apply_d4_transform(tensor, 5).shape == (3, 5, 4)


def test_crop_aligned_pair_center() -> None:
    hr = torch.zeros(3, 16, 16)
    lr = torch.zeros(3, 4, 4)
    hr_patch, lr_patch = crop_aligned_pair(hr, lr, patch_size=8, scale=4, mode="center")
    assert hr_patch.shape == (3, 8, 8)
    assert lr_patch.shape == (3, 2, 2)


def test_phase2_dataset_and_collate() -> None:
    dataset = Phase2Dataset([_record(), _record()], scale=4, patch_size=4, patch_mode="center")
    item = dataset[0]
    assert item["lr_key"] == "lrx4"
    assert item["hr"].shape == (3, 4, 4)
    assert item["lr"].shape == (3, 1, 1)
    batch = collate_phase2_batch([dataset[0], dataset[1]])
    assert batch["hr"].shape == (2, 3, 4, 4)
    assert batch["lr"].shape == (2, 3, 1, 1)


def test_lr_key_from_scale() -> None:
    assert lr_key_from_scale("x4") == "lrx4"
    assert lr_key_from_scale("x8") == "lrx8"
    with pytest.raises(ValueError):
        normalize_scale("x2")
    with pytest.raises(ValueError):
        lr_key_from_scale(2)
