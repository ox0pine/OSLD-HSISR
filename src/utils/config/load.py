from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in {path}, got {type(data)!r}")
    return data


def resolve_project_path(repo_root: Path | str, maybe_relative: Path | str) -> Path:
    candidate = Path(maybe_relative).expanduser()
    return candidate if candidate.is_absolute() else Path(repo_root).expanduser() / candidate


def load_config(repo_root: Path | str, config_path: Path | str) -> dict[str, Any]:
    """Load a single self-contained dataset YAML config and resolve paths/shared fields."""
    repo_root = Path(repo_root).expanduser().resolve()
    resolved_path = resolve_project_path(repo_root, config_path)
    cfg = copy.deepcopy(load_yaml(resolved_path))

    dataset = cfg.setdefault("dataset", {})
    if "root" not in dataset:
        raise KeyError(f"Config {resolved_path} must define dataset.root")
    dataset["root"] = str(resolve_project_path(repo_root, dataset["root"]))
    dataset.setdefault("expected_bands", int(dataset["bands"]))
    dataset.setdefault("splits", {"train": "train", "val": "val", "test": "test"})

    codec = cfg.setdefault("codec", {})
    codec.setdefault("dataset_name", dataset["name"])
    codec.setdefault("bands", int(dataset["bands"]))

    diffusion = cfg.setdefault("diffusion", {})
    diffusion["latent"] = copy.deepcopy(codec.get("latent", {}))

    cfg["repo_root"] = str(repo_root)
    cfg["config_path"] = str(resolved_path)
    return cfg


def get_diffusion_config(config: dict[str, Any], scale: int) -> dict[str, Any]:
    """Return diffusion model config with scale-specific denoiser settings applied."""
    diffusion = copy.deepcopy(config["diffusion"])
    scale_cfg = config.get("phase2", {}).get("scales", {}).get(f"x{int(scale)}", {})
    if "res_blocks" in scale_cfg:
        diffusion.setdefault("denoiser", {})["res_blocks"] = int(scale_cfg["res_blocks"])
    return diffusion
