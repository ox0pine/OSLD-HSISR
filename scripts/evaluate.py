#!/usr/bin/env python3
"""Evaluate OSLD-HSISR (Phase 1 codec, Phase 2 DDIM-5, Phase 3 one-step NFE=1)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engines import evaluate_phase1, evaluate_phase2, evaluate_phase3
from src.engines.common import CHECKPOINT_KINDS, DEFAULT_CHECKPOINT_KIND
from src.utils.config import load_config
from src.utils.device import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate OSLD-HSISR")
    parser.add_argument("--config", required=True, help="Dataset config YAML, e.g. configs/pavia_centre.yaml")
    parser.add_argument("--phase", choices=("1", "2", "3", "all"), default="all", help="Evaluation stage")
    parser.add_argument("--scale", type=int, choices=(4, 8), default=4, help="Upscaling factor for Phase 2 and 3")
    parser.add_argument("--checkpoint", default=None, help="Explicit checkpoint path for a single phase")
    parser.add_argument("--checkpoint-kind", choices=CHECKPOINT_KINDS, default=DEFAULT_CHECKPOINT_KIND)
    parser.add_argument("--split", default="test", help="Dataset split to evaluate")
    parser.add_argument("--sample-steps", type=int, default=None, help="Override Phase 2 DDIM steps")
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, cuda, cuda:0")
    parser.add_argument("--no-save", action="store_true", help="Print metrics only without saving CSVs or figures")
    args = parser.parse_args()
    if args.phase == "all" and args.checkpoint is not None:
        parser.error("--checkpoint requires a single --phase (1, 2, or 3)")
    return args


def main() -> None:
    args = parse_args()
    config = load_config(REPO_ROOT, args.config)
    device = resolve_device(args.device)

    phases = ("1", "2", "3") if args.phase == "all" else (args.phase,)
    save = not args.no_save

    for phase in phases:
        if phase == "1":
            metrics = evaluate_phase1(config, device, checkpoint=args.checkpoint, checkpoint_kind=args.checkpoint_kind, split=args.split, save=save)
        elif phase == "2":
            metrics = evaluate_phase2(
                config,
                args.scale,
                device,
                checkpoint=args.checkpoint,
                checkpoint_kind=args.checkpoint_kind,
                split=args.split,
                sample_steps=args.sample_steps,
                save=save,
            )
        else:
            metrics = evaluate_phase3(
                config,
                args.scale,
                device,
                checkpoint=args.checkpoint,
                checkpoint_kind=args.checkpoint_kind,
                split=args.split,
                save=save,
            )
        print(f"Phase {phase} ({args.split}): {metrics}")


if __name__ == "__main__":
    main()
