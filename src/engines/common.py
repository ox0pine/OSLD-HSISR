"""Shared training, inference, evaluation, and path utilities for OSLD-HSISR."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.codec.models import build_codec_model
from src.diffusion import StructuredResidualNormalizer, linear_beta_schedule
from src.diffusion.process.targets import (
    StructuredCondition,
    StructuredLatentState,
    structured_condition_from_codec_state,
    structured_residual_from_codec_states,
)
from src.diffusion.process.training import StructuredDiffusionProcess
from src.metrics.tables import compute_all_metrics, mean_metric_rows
from src.utils.checkpoint import load_checkpoint
from src.utils.config import resolve_project_path

CHECKPOINT_KINDS = ("train_last", "val_best")
DEFAULT_CHECKPOINT_KIND = "val_best"
DEFAULT_AUGMENTATION = {"enabled": True, "mode": "virtual_d4", "train_only": True}


def validate_checkpoint_kind(kind: str) -> str:
    kind = str(kind)
    if kind not in CHECKPOINT_KINDS:
        raise ValueError(f"Unsupported checkpoint kind: {kind}. Expected one of: {', '.join(CHECKPOINT_KINDS)}")
    return kind


def checkpoint_dir(config: dict[str, Any], phase: int, scale: int | None = None) -> Path:
    root = Path(config.get("repo_root", ".")) / "checkpoint" / f"phase{int(phase)}" / str(config["dataset"]["name"])
    return root / f"x{int(scale)}" if scale is not None else root


def checkpoint_path(
    config: dict[str, Any],
    phase: int,
    scale: int | None = None,
    kind: str = DEFAULT_CHECKPOINT_KIND,
) -> Path:
    return checkpoint_dir(config, phase, scale=scale) / f"{validate_checkpoint_kind(kind)}.pt"


def output_dir(config: dict[str, Any], phase: int, scale: int | None = None) -> Path:
    root = Path(config.get("repo_root", ".")) / "output" / f"phase{int(phase)}" / str(config["dataset"]["name"])
    return root / f"x{int(scale)}" if scale is not None else root


def resolve_resume_path(resume: str | bool | None, default_last_path: Path, repo_root: Path) -> Path | None:
    if not resume:
        return None
    if resume is True or str(resume).lower() in {"auto", "last", "true"}:
        return default_last_path if default_last_path.exists() else None
    path = resolve_project_path(repo_root, str(resume))
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path


def set_trainable(module: nn.Module, trainable: bool) -> None:
    module.train(trainable)
    for parameter in module.parameters():
        parameter.requires_grad_(trainable)


def mean_logs(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {
        key: float(sum(row[key] for row in rows if key in row) / max(1, sum(1 for row in rows if key in row)))
        for key in keys
    }


def load_frozen_codec(
    config: dict[str, Any],
    device: torch.device,
    checkpoint: str | Path | None = None,
) -> tuple[nn.Module, str]:
    ckpt_path = (
        resolve_project_path(config.get("repo_root", "."), checkpoint)
        if checkpoint is not None
        else checkpoint_path(config, phase=1, kind="val_best")
    )
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Phase 1 codec checkpoint not found: {ckpt_path}")
    codec = build_codec_model(config["codec"]).to(device)
    load_checkpoint(ckpt_path, codec, map_location=device, mode="model")
    set_trainable(codec, False)
    codec.eval()
    return codec, str(ckpt_path)


def build_diffusion_process(config: dict[str, Any]) -> StructuredDiffusionProcess:
    diff_cfg = config["diffusion"]
    return StructuredDiffusionProcess(
        linear_beta_schedule(
            int(diff_cfg.get("num_train_timesteps", 1000)),
            beta_start=float(diff_cfg.get("beta_start", 1.0e-4)),
            beta_end=float(diff_cfg.get("beta_end", 0.02)),
        )
    )


def encode_lr_condition(
    codec: nn.Module,
    lr: Tensor,
    *,
    scale: int,
    target_hw: tuple[int, int] | None = None,
) -> tuple[StructuredCondition, Any, StructuredLatentState]:
    """Encode only bicubic-upsampled LR-HSI (no HR access) for inference."""
    if target_hw is None:
        target_hw = (int(lr.shape[-2]) * int(scale), int(lr.shape[-1]) * int(scale))
    with torch.no_grad():
        lr_up = F.interpolate(lr, size=target_hw, mode="bicubic", align_corners=False)
        lr_state = codec.encode(lr_up)
    condition = structured_condition_from_codec_state(lr_state, scale=scale)
    shape_like = StructuredLatentState(z=lr_state.z, b=lr_state.b)
    return condition, lr_state, shape_like


def encode_hr_lr_residual(
    codec: nn.Module,
    hr: Tensor,
    lr: Tensor,
    *,
    scale: int,
) -> tuple[StructuredLatentState, StructuredCondition, Any, Any]:
    """Encode paired HR and bicubic-upsampled LR for training supervision."""
    with torch.no_grad():
        lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)
        hr_state = codec.encode(hr)
        lr_state = codec.encode(lr_up)
    target = structured_residual_from_codec_states(hr_state, lr_state)
    condition = structured_condition_from_codec_state(lr_state, scale=scale)
    return target, condition, hr_state, lr_state


def normalize_condition(
    condition: StructuredCondition,
    normalizer: StructuredResidualNormalizer,
) -> StructuredCondition:
    normalized = condition.clone()
    if normalizer.enabled:
        norm_state = normalizer.normalize(StructuredLatentState(condition.z, condition.b))
        normalized.z = norm_state.z
        normalized.b = norm_state.b
    return normalized


def apply_condition_dropout(condition: StructuredCondition, probability: float) -> StructuredCondition:
    if probability <= 0.0:
        return condition
    mask = torch.rand(condition.z.shape[0], device=condition.z.device) < float(probability)
    if not mask.any():
        return condition
    dropped = condition.clone()
    dropped.z[mask] = 0.0
    dropped.b[mask] = 0.0
    dropped.m[mask] = 0.0
    return dropped


def tensor_chw_to_hwc_numpy(x: Tensor) -> np.ndarray:
    value = x.detach().cpu().clamp(0.0, 1.0)
    if value.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got {tuple(value.shape)}")
    return value.permute(1, 2, 0).numpy()


def evaluate_sr_batch(sr: Tensor, hr: Tensor, scale: int = 4, data_range: float = 1.0) -> list[dict[str, float]]:
    if sr.shape != hr.shape:
        raise ValueError(f"SR/HR shape mismatch: {tuple(sr.shape)} vs {tuple(hr.shape)}")
    return [
        compute_all_metrics(tensor_chw_to_hwc_numpy(pred), tensor_chw_to_hwc_numpy(target), scale=scale, data_range=data_range)
        for pred, target in zip(sr, hr)
    ]


def summarize_metric_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    numeric_rows = [{k: v for k, v in row.items() if isinstance(v, (int, float))} for row in rows]
    return mean_metric_rows(numeric_rows)


def save_metric_csvs(root: Path | str, rows: list[dict[str, Any]], summary: dict[str, float]) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if summary:
        with (root / "summary_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
            writer.writeheader()
            writer.writerow(summary)
    if rows:
        with (root / "per_sample_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def resolve_rgb_bands(dataset_cfg: dict[str, Any], num_bands: int) -> list[int]:
    bands = dataset_cfg.get("rgb_bands") or [int(num_bands * 0.75), int(num_bands * 0.5), int(num_bands * 0.25)]
    return [min(max(int(band), 0), num_bands - 1) for band in bands]


def _make_rgb(cube: np.ndarray, rgb_bands: list[int]) -> np.ndarray:
    rgb = cube[..., rgb_bands].astype(np.float32)
    rgb = rgb - float(rgb.min())
    denom = float(rgb.max())
    return rgb / denom if denom > 0.0 else rgb


def save_visualization(
    target: np.ndarray,
    prediction: np.ndarray,
    figures_dir: Path,
    sample_id: object,
    rgb_bands: list[int],
    title: str,
) -> None:
    safe_id = str(sample_id).replace("/", "_").replace(":", "_").replace(" ", "_")
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(_make_rgb(target, rgb_bands))
    axes[0].set_title("HR")
    axes[1].imshow(_make_rgb(prediction, rgb_bands))
    axes[1].set_title(title)
    im = axes[2].imshow(np.mean(np.abs(prediction - target), axis=-1), cmap="magma")
    axes[2].set_title("Mean Abs Error")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{safe_id}.png", dpi=150)
    plt.close(fig)
