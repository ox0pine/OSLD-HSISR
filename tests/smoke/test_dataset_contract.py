from pathlib import Path

import pytest

from src.data.datasets import build_dataset
from src.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "config_rel",
    [
        "configs/chikusei.yaml",
        "configs/houston2018.yaml",
        "configs/pavia_centre.yaml",
    ],
)
def test_dataset_contract(config_rel: str) -> None:
    dataset_cfg = load_config(REPO_ROOT, config_rel)["dataset"]
    dataset_root = Path(dataset_cfg["root"])
    if not dataset_root.exists():
        pytest.skip(f"Dataset directory not found (download/preprocess first): {dataset_root}")

    dataset = build_dataset(dataset_cfg)
    train_records = dataset.iter_split("train", limit=1)
    assert train_records, f"no train samples for {dataset.name}"
    sample = train_records[0]
    assert sample.hr.dtype.name == "float32"
    assert sample.hr.shape[-1] == dataset.expected_bands
    assert sample.lrx4.shape[-1] == dataset.expected_bands
    assert sample.lrx4.shape[0] * 4 == sample.hr.shape[0]
    assert sample.lrx4.shape[1] * 4 == sample.hr.shape[1]

    test_records = dataset.iter_split("test", limit=1)
    assert test_records, f"no test samples for {dataset.name}"
    assert test_records[0].hr.shape[-1] == dataset.expected_bands
    assert test_records[0].lrx4.shape[0] * 4 == test_records[0].hr.shape[0]
    assert test_records[0].lrx4.shape[1] * 4 == test_records[0].hr.shape[1]
