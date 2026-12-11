#!/usr/bin/env python3
"""Prepare Chikusei, Houston2018, or Pavia_Centre datasets in pure Python.

Replaces the legacy MATLAB preprocessing scripts using MATLAB-compatible
antialiased bicubic downsampling and exact benchmark spatial partitions.

Examples:
  python scripts/prepare_dataset.py \
    --dataset chikusei \
    --raw-path raw_data/Chikusei/HyperspecVNIR_Chikusei_20140729.mat

  python scripts/prepare_dataset.py \
    --dataset houston2018 \
    --raw-path raw_data/Houston2018/houston_hsi.mat

  python scripts/prepare_dataset.py \
    --dataset pavia_centre \
    --raw-path raw_data/Pavia_Centre/Pavia.mat
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocessing import prepare_benchmark_dataset, resolve_dataset_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split raw HSI benchmark cubes into train/val/test .mat files in pure Python."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Benchmark dataset name: chikusei | houston2018 | pavia_centre",
    )
    parser.add_argument(
        "--raw-path",
        required=True,
        help="Path to the raw .mat (v5 or v7.3) or .npy hyperspectral cube.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output dataset directory (default: dataset/<Dataset>).",
    )
    parser.add_argument(
        "--key",
        default=None,
        help="Explicit variable name inside the raw .mat file (auto-detected if omitted).",
    )
    parser.add_argument("--patch-size", type=int, default=None, help="Training patch size (default: 64).")
    parser.add_argument("--stride", type=int, default=None, help="Patch extraction stride (default: 32).")
    parser.add_argument("--val-ratio", type=float, default=None, help="Validation split fraction (default: 0.1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for validation split (default: 42).")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing .mat files in target train/val/test directories before generating.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = resolve_dataset_spec(args.dataset)
    output_dir = Path(args.output_dir) if args.output_dir else REPO_ROOT / "dataset" / spec.name
    summary = prepare_benchmark_dataset(
        dataset_name=spec.name,
        raw_path=args.raw_path,
        output_dir=output_dir,
        key=args.key,
        patch_size=args.patch_size,
        stride=args.stride,
        val_ratio=args.val_ratio,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
