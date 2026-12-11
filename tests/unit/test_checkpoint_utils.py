from collections import OrderedDict

import pytest
import torch

from src.engines.common import CHECKPOINT_KINDS, DEFAULT_CHECKPOINT_KIND, validate_checkpoint_kind
from src.utils.checkpoint import load_checkpoint, normalize_state_dict_keys, save_checkpoint


def test_checkpoint_kinds_use_validation_selection_only() -> None:
    assert CHECKPOINT_KINDS == ("train_last", "val_best")
    assert DEFAULT_CHECKPOINT_KIND == "val_best"
    assert validate_checkpoint_kind("val_best") == "val_best"
    with pytest.raises(ValueError):
        validate_checkpoint_kind("test_best")
    with pytest.raises(ValueError):
        validate_checkpoint_kind("val_bset")


def test_normalize_state_dict_removes_module_prefix() -> None:
    model = torch.nn.Linear(2, 1)
    prefixed = OrderedDict((f"module.{key}", value.clone()) for key, value in model.state_dict().items())
    normalized = normalize_state_dict_keys(prefixed, model)
    assert list(normalized.keys()) == list(model.state_dict().keys())


def test_save_and_load_checkpoint_roundtrip(tmp_path) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, optimizer=optimizer, epoch=2, best_metric=31.0, config={"a": 1})
    loaded_model = torch.nn.Linear(2, 1)
    payload = load_checkpoint(path, loaded_model)
    for lhs, rhs in zip(model.parameters(), loaded_model.parameters()):
        assert torch.equal(lhs, rhs)
    assert payload["epoch"] == 2
    assert payload["best_metric"] == 31.0
