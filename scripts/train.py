#!/usr/bin/env python3
"""Train OSLD-HSISR (Phase 1 codec, Phase 2 diffusion, Phase 3 one-step distillation)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engines import Phase1Trainer, Phase2Trainer, Phase3Trainer
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train OSLD-HSISR")
    parser.add_argument("--config", required=True, help="Dataset config YAML (e.g. configs/pavia_centre.yaml)")
    parser.add_argument("--phase", choices=("1", "2", "3", "all"), default="all", help="Training stage (default: all)")
    parser.add_argument("--scale", type=int, choices=(4, 8), default=4, help="Upscaling factor for Phase 2/3 (default: 4)")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override (single phase only)")
    parser.add_argument("--resume", nargs="?", const="auto", default=None, help="Resume from train_last.pt or a given checkpoint path")
    parser.add_argument("--device", default="auto", help="Torch device (auto, cpu, cuda, cuda:0)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(REPO_ROOT, args.config)
    seed_everything(int(config.get("seed", 123)))
    device = resolve_device(args.device)

    phases = ("1", "2", "3") if args.phase == "all" else (args.phase,)
    epochs = args.epochs if args.phase != "all" else None
    resume = args.resume if args.phase != "all" else None

    for phase in phases:
        if phase == "1":
            Phase1Trainer(config, device, epochs=epochs, resume=resume).fit()
        elif phase == "2":
            Phase2Trainer(config, args.scale, device, epochs=epochs, resume=resume).fit()
        elif phase == "3":
            Phase3Trainer(config, args.scale, device, epochs=epochs, resume=resume).fit()


if __name__ == "__main__":
    main()
