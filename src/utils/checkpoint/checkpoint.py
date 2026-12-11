from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def normalize_state_dict_keys(state_dict: dict[str, Any], target_model: torch.nn.Module) -> OrderedDict[str, Any]:
    normalized = OrderedDict(state_dict)
    target_state_dict = unwrap_model(target_model).state_dict()
    if not normalized or not target_state_dict:
        return normalized
    saved_has_module_prefix = all(str(key).startswith("module.") for key in normalized)
    target_has_module_prefix = all(str(key).startswith("module.") for key in target_state_dict)
    if saved_has_module_prefix and not target_has_module_prefix:
        return OrderedDict((str(key)[7:], value) for key, value in normalized.items())
    if target_has_module_prefix and not saved_has_module_prefix:
        return OrderedDict((f"module.{key}", value) for key, value in normalized.items())
    return normalized


def save_checkpoint(
    path: Path | str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    epoch: int = 0,
    best_metric: float | None = None,
    config: dict[str, Any] | None = None,
    **extra: Any,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": unwrap_model(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "best_metric": best_metric,
        "config": config or {},
    }
    payload.update(extra)
    torch.save(payload, target)


def _torch_load(path: Path, map_location: str | torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_checkpoint(
    path: Path | str,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    mode: str = "full",
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    payload = _torch_load(Path(path), map_location=map_location)
    if model is None:
        return payload
    state_dict = payload["model_state_dict"]
    normalized_state_dict = normalize_state_dict_keys(state_dict, model)
    unwrap_model(model).load_state_dict(normalized_state_dict, strict=strict)
    if mode == "full":
        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
    return payload
