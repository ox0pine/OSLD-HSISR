#!/usr/bin/env python3
"""Fast synthetic-data smoke test covering all 3 phases of OSLD-HSISR."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.io
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engines import (
    Phase1Trainer,
    Phase2Trainer,
    Phase3Trainer,
    evaluate_phase1,
    evaluate_phase2,
    evaluate_phase3,
)
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.seed import seed_everything


def _make_synthetic_dataset(root: Path, bands: int = 24, patch_size: int = 32) -> None:
    rng = np.random.default_rng(123)
    for split, count in (("train", 4), ("val", 2), ("test", 2)):
        split_dir = root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            hr = rng.random((patch_size, patch_size, bands), dtype=np.float32)
            record = {
                "hr": hr,
                "lrx4": hr[::4, ::4, :].astype(np.float32),
                "lrx8": hr[::8, ::8, :].astype(np.float32),
            }
            scipy.io.savemat(split_dir / f"sample_{idx:03d}.mat", record)


def _write_synthetic_config(work_root: Path, bands: int = 24) -> Path:
    cfg = {
        "seed": 123,
        "dataset": {
            "name": "Synthetic",
            "root": "dataset/Synthetic",
            "bands": bands,
            "rgb_bands": [18, 10, 2],
        },
        "codec": {
            "grouping": {"width": 8, "overlap": 2},
            "latent": {"z_channels": 8, "boundary_channels": 4, "memory_tokens": 2, "memory_channels": 8},
            "encoder": {"hidden_channels": 24, "num_res_blocks": 1, "downsample_factor": 2},
            "decoder": {"hidden_channels": 24, "num_res_blocks": 1, "upsample_factor": 2},
            "fusion": {"num_blocks": 1, "relation_hidden_dim": 16},
            "relation": {"num_blocks": 1, "memory_heads": 2},
        },
        "diffusion": {
            "num_train_timesteps": 20,
            "beta_start": 1.0e-4,
            "beta_end": 0.02,
            "sample_steps": 5,
            "condition_dropout": 0.1,
            "timestep_embedding": {"dim": 32, "hidden_dim": 64},
            "denoiser": {"inner_channel": 24, "channel_mults": [1, 2], "res_blocks": 1, "norm_groups": 8},
        },
        "phase1": {"epochs": 1, "batch_size": 2, "lr": 5.0e-4, "min_lr": 1.0e-5, "weight_decay": 1.0e-5},
        "phase2": {
            "epochs": 1,
            "weight_decay": 1.0e-5,
            "scales": {"x4": {"batch_size": 2, "lr": 2.0e-4, "min_lr": 1.0e-5, "res_blocks": 1}},
        },
        "phase3": {"epochs": 1, "batch_size": 2, "lr": 1.0e-4, "min_lr": 1.0e-5, "weight_decay": 1.0e-5},
    }
    path = work_root / "configs" / "synthetic.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the 3-phase OSLD-HSISR pipeline on synthetic data.")
    parser.add_argument("--device", default="auto", help="Torch device (auto, cpu, cuda, cuda:0).")
    args = parser.parse_args()

    seed_everything(123)
    device = resolve_device(args.device)
    print(f"[verify_synthetic] Using device: {device}")

    with tempfile.TemporaryDirectory(prefix="osld_hsisr_verify_") as tmp:
        work_root = Path(tmp)
        _make_synthetic_dataset(work_root / "dataset" / "Synthetic")
        cfg = load_config(work_root, _write_synthetic_config(work_root))

        Phase1Trainer(cfg, device).fit()
        print("[verify_synthetic] Phase 1:", evaluate_phase1(cfg, device, save=False))

        Phase2Trainer(cfg, scale=4, device=device).fit()
        print("[verify_synthetic] Phase 2:", evaluate_phase2(cfg, scale=4, device=device, save=False))

        Phase3Trainer(cfg, scale=4, device=device).fit()
        print("[verify_synthetic] Phase 3:", evaluate_phase3(cfg, scale=4, device=device, save=False))

    print("[verify_synthetic] All 3 phases completed successfully.")


if __name__ == "__main__":
    main()
