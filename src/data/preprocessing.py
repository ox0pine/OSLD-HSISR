"""Pure-Python hyperspectral dataset preprocessing and train/val/test splitting.

Reproduces the benchmark spatial partitions, normalization, 64x64 overlapping patch
extraction (stride 32), 10% validation split, and MATLAB-compatible bicubic
downsampling (x4/x8) for Chikusei, Houston2018, and Pavia Centre.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat, savemat


@dataclass(frozen=True)
class BenchmarkDatasetSpec:
    name: str
    patch_prefix: str
    expected_bands: int
    default_keys: tuple[str, ...]
    valid_crop: tuple[int, int, int, int] | None  # (top, bottom, left, right), 0-based end-exclusive
    test_region: str  # "top_grid" or "left_strip"
    test_crop_size: int
    test_rows: int
    test_cols: int
    patch_size: int = 64
    stride: int = 32
    val_ratio: float = 0.1


DATASET_SPECS: dict[str, BenchmarkDatasetSpec] = {
    "Chikusei": BenchmarkDatasetSpec(
        name="Chikusei",
        patch_prefix="Chikusei",
        expected_bands=128,
        default_keys=("chikusei", "img", "data"),
        valid_crop=(106, 2410, 143, 2191),  # 2304 x 2048 valid center region
        test_region="top_grid",
        test_crop_size=256,
        test_rows=2,
        test_cols=8,
    ),
    "Houston2018": BenchmarkDatasetSpec(
        name="Houston2018",
        patch_prefix="Houston",
        expected_bands=50,
        default_keys=("Houston", "houston_hsi", "houston", "img", "data"),
        valid_crop=None,
        test_region="top_grid",
        test_crop_size=128,
        test_rows=2,
        test_cols=16,
    ),
    "Pavia_Centre": BenchmarkDatasetSpec(
        name="Pavia_Centre",
        patch_prefix="Pavia",
        expected_bands=102,
        default_keys=("pavia", "paviaC", "img", "data"),
        valid_crop=None,
        test_region="left_strip",
        test_crop_size=128,
        test_rows=8,
        test_cols=1,
    ),
}

DATASET_ALIASES: dict[str, str] = {
    "chikusei": "Chikusei",
    "houston2018": "Houston2018",
    "houston": "Houston2018",
    "houstonu": "Houston2018",
    "pavia_centre": "Pavia_Centre",
    "pavia_center": "Pavia_Centre",
    "pavia": "Pavia_Centre",
}


def resolve_dataset_spec(name: str) -> BenchmarkDatasetSpec:
    canonical = DATASET_ALIASES.get(name.strip().lower(), name.strip())
    if canonical not in DATASET_SPECS:
        allowed = ", ".join(sorted(DATASET_SPECS))
        raise ValueError(f"Unsupported dataset: {name!r}. Expected one of: {allowed}")
    return DATASET_SPECS[canonical]


def _cubic_kernel(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    absx = np.abs(x)
    absx2 = absx * absx
    absx3 = absx2 * absx
    return (
        (1.5 * absx3 - 2.5 * absx2 + 1.0) * (absx <= 1.0)
        + (-0.5 * absx3 + 2.5 * absx2 - 4.0 * absx + 2.0) * ((1.0 < absx) & (absx <= 2.0))
    )


def _resize_contributions(
    in_length: int,
    out_length: int,
    scale: float,
    kernel_width: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    if scale < 1.0:
        def kernel(x: np.ndarray) -> np.ndarray:
            return scale * _cubic_kernel(scale * x)

        effective_width = kernel_width / scale
    else:
        kernel = _cubic_kernel
        effective_width = kernel_width

    x = np.arange(1, out_length + 1, dtype=np.float64)
    u = x / scale + 0.5 * (1.0 - 1.0 / scale)
    left = np.floor(u - effective_width / 2.0)
    width = int(np.ceil(effective_width)) + 2
    indices = left[:, None] + np.arange(width) - 1
    weights = kernel(u[:, None] - indices - 1)
    weights = weights / np.sum(weights, axis=1, keepdims=True)
    reflected = np.concatenate((np.arange(in_length), np.arange(in_length - 1, -1, step=-1))).astype(np.int32)
    indices = reflected[np.mod(indices.astype(np.int32), reflected.size)]
    keep = np.nonzero(np.any(weights, axis=0))[0]
    return weights[:, keep], indices[:, keep]


def _resize_along_dim(image: np.ndarray, dim: int, weights: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if dim == 0:
        gathered = image[indices, :, :].astype(np.float64)
        return np.einsum("op,opwc->owc", weights, gathered)
    gathered = image[:, indices, :].astype(np.float64)
    return np.einsum("op,hopc->hoc", weights, gathered)


def bicubic_resize(image: np.ndarray, output_hw: tuple[int, int]) -> np.ndarray:
    """Resize an HWC image using antialiased bicubic interpolation (MATLAB imresize parity)."""
    if image.ndim != 3:
        raise ValueError(f"Expected 3D HWC array, got shape {image.shape}")
    in_h, in_w, _ = image.shape
    out_h, out_w = int(output_hw[0]), int(output_hw[1])
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"Output dimensions must be positive, got {output_hw}")

    scales = [float(out_h) / float(in_h), float(out_w) / float(in_w)]
    order = np.argsort(np.asarray(scales))
    weights: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    for dim, (in_len, out_len) in enumerate(((in_h, out_h), (in_w, out_w))):
        w, idx = _resize_contributions(in_len, out_len, scales[dim])
        weights.append(w)
        indices.append(idx)

    resized = np.asarray(image, dtype=np.float64)
    for dim in order:
        resized = _resize_along_dim(resized, int(dim), weights[int(dim)], indices[int(dim)])
    return resized.astype(np.float32)


def make_multiscale_record(hr: np.ndarray, scales: tuple[int, ...] = (4, 8)) -> dict[str, np.ndarray]:
    """Build a dict containing hr and bicubic-downsampled lrx{4,8} arrays in float32."""
    hr_f32 = np.asarray(hr, dtype=np.float32)
    h, w, _ = hr_f32.shape
    record: dict[str, np.ndarray] = {"hr": hr_f32}
    for scale in scales:
        if h % scale != 0 or w % scale != 0:
            raise ValueError(f"HR shape {(h, w)} is not divisible by scale {scale}")
        record[f"lrx{scale}"] = bicubic_resize(hr_f32, (h // scale, w // scale))
    return record


def _select_cube_key(available_keys: list[str], preferred_keys: tuple[str, ...], explicit_key: str | None) -> str:
    if explicit_key is not None:
        if explicit_key not in available_keys:
            raise KeyError(f"Key {explicit_key!r} not found. Available keys: {available_keys}")
        return explicit_key
    for candidate in preferred_keys:
        if candidate in available_keys:
            return candidate
    if len(available_keys) == 1:
        return available_keys[0]
    raise KeyError(
        f"Could not infer HSI variable key from {available_keys}. "
        f"Pass --key explicitly (tried defaults: {list(preferred_keys)})."
    )


def load_raw_hsi_cube(
    raw_path: Path | str,
    *,
    key: str | None = None,
    preferred_keys: tuple[str, ...] = ("img", "data"),
    expected_bands: int | None = None,
) -> np.ndarray:
    """Load a 3D HWC hyperspectral cube from MATLAB v5/v7.3 `.mat` or `.npy` files."""
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {path}")

    if path.suffix.lower() == ".npy":
        cube = np.load(path)
    else:
        try:
            payload = loadmat(path)
            data_keys = [k for k in payload.keys() if not k.startswith("__")]
            chosen = _select_cube_key(data_keys, preferred_keys, key)
            cube = np.asarray(payload[chosen])
        except NotImplementedError as exc:
            try:
                import h5py
            except ImportError as h5_exc:
                raise ImportError(
                    f"{path} is a MATLAB v7.3 (HDF5) .mat file. Install `h5py` (`pip install h5py`) to read it."
                ) from h5_exc
            with h5py.File(path, "r") as handle:
                data_keys = [k for k in handle.keys() if not k.startswith("#")]
                chosen = _select_cube_key(data_keys, preferred_keys, key)
                raw = np.asarray(handle[chosen])
            # MATLAB v7.3 stores Fortran-order (H, W, C) as HDF5 (C, W, H); reverse axes back to (H, W, C).
            if raw.ndim == 3:
                if expected_bands is not None and raw.shape[-1] == expected_bands and raw.shape[0] != expected_bands:
                    cube = raw
                else:
                    cube = np.transpose(raw, (2, 1, 0))
            else:
                cube = raw

    if cube.ndim != 3:
        raise ValueError(f"Expected 3D HSI cube (H, W, C), got shape {cube.shape} from {path}")
    if expected_bands is not None and cube.shape[-1] != expected_bands:
        raise ValueError(
            f"Expected {expected_bands} spectral bands in last axis, got shape {cube.shape} from {path}"
        )
    return cube


def normalize_cube(cube: np.ndarray) -> np.ndarray:
    """Normalize cube by its global maximum to [0, 1] float32 (matching benchmark protocol)."""
    cube_f64 = np.asarray(cube, dtype=np.float64)
    max_val = float(np.max(cube_f64))
    if not np.isfinite(max_val) or max_val <= 0.0:
        raise ValueError(f"Invalid maximum value {max_val} while normalizing HSI cube")
    return (cube_f64 / max_val).astype(np.float32)


def partition_hsi_cube(cube: np.ndarray, spec: BenchmarkDatasetSpec) -> tuple[list[np.ndarray], np.ndarray]:
    """Apply valid-region crop and split into non-overlapping test crops and training region."""
    work = cube
    if spec.valid_crop is not None:
        top, bottom, left, right = spec.valid_crop
        if work.shape[0] < bottom or work.shape[1] < right:
            raise ValueError(
                f"Cube shape {work.shape} is smaller than required valid crop "
                f"[{top}:{bottom}, {left}:{right}] for {spec.name}"
            )
        work = work[top:bottom, left:right, :]

    work = normalize_cube(work)
    h, w, _ = work.shape
    crop_sz = spec.test_crop_size

    test_crops: list[np.ndarray] = []
    if spec.test_region == "top_grid":
        req_h = spec.test_rows * crop_sz
        req_w = spec.test_cols * crop_sz
        if h <= req_h or w < req_w:
            raise ValueError(
                f"Cube shape {work.shape} is too small for top_grid test split ({req_h}x{req_w}) of {spec.name}"
            )
        for row in range(spec.test_rows):
            for col in range(spec.test_cols):
                r0 = row * crop_sz
                c0 = col * crop_sz
                test_crops.append(work[r0 : r0 + crop_sz, c0 : c0 + crop_sz, :])
        train_region = work[req_h:, :, :]
    elif spec.test_region == "left_strip":
        req_h = spec.test_rows * crop_sz
        req_w = spec.test_cols * crop_sz
        if h < req_h or w <= req_w:
            raise ValueError(
                f"Cube shape {work.shape} is too small for left_strip test split ({req_h}x{req_w}) of {spec.name}"
            )
        for row in range(spec.test_rows):
            r0 = row * crop_sz
            test_crops.append(work[r0 : r0 + crop_sz, :req_w, :])
        train_region = work[:, req_w:, :]
    else:
        raise ValueError(f"Unsupported test_region mode: {spec.test_region!r}")

    return test_crops, train_region


def extract_patch_coordinates(
    height: int,
    width: int,
    patch_size: int = 64,
    stride: int = 32,
) -> list[tuple[int, int]]:
    """Return (top, left) coordinates for sliding-window patch extraction."""
    if height < patch_size or width < patch_size:
        raise ValueError(f"Train region {(height, width)} is smaller than patch_size {patch_size}")
    if stride <= 0:
        raise ValueError(f"Stride must be positive, got {stride}")
    rows = range(0, height - patch_size + 1, stride)
    cols = range(0, width - patch_size + 1, stride)
    return [(r, c) for r in rows for c in cols]


def prepare_benchmark_dataset(
    dataset_name: str,
    raw_path: Path | str,
    output_dir: Path | str,
    *,
    key: str | None = None,
    patch_size: int | None = None,
    stride: int | None = None,
    val_ratio: float | None = None,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate train/, val/, and test/ `.mat` splits from a raw benchmark HSI cube."""
    spec = resolve_dataset_spec(dataset_name)
    out_root = Path(output_dir)
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    test_dir = out_root / "test"

    if not overwrite:
        for split_dir in (train_dir, val_dir, test_dir):
            if split_dir.exists() and any(split_dir.glob("*.mat")):
                raise FileExistsError(
                    f"Output directory already contains .mat files: {split_dir}. "
                    "Pass --overwrite to regenerate."
                )
    else:
        for split_dir in (train_dir, val_dir, test_dir):
            if split_dir.exists():
                for existing in split_dir.glob("*.mat"):
                    existing.unlink()

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    raw_cube = load_raw_hsi_cube(
        raw_path,
        key=key,
        preferred_keys=spec.default_keys,
        expected_bands=spec.expected_bands,
    )
    test_crops, train_region = partition_hsi_cube(raw_cube, spec)

    # Save stacked test file (<Dataset>_test.mat) with shape (N, H, W, C)
    test_records = [make_multiscale_record(crop) for crop in test_crops]
    stacked_test = {
        k: np.stack([rec[k] for rec in test_records], axis=0).astype(np.float32)
        for k in ("hr", "lrx4", "lrx8")
    }
    test_mat_path = test_dir / f"{spec.name}_test.mat"
    savemat(test_mat_path, stacked_test)

    # Extract overlapping training patches and split into train / val deterministically
    eff_patch_size = spec.patch_size if patch_size is None else int(patch_size)
    eff_stride = spec.stride if stride is None else int(stride)
    eff_val_ratio = spec.val_ratio if val_ratio is None else float(val_ratio)
    if not (0.0 <= eff_val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0, 1), got {eff_val_ratio}")

    coords = extract_patch_coordinates(
        train_region.shape[0],
        train_region.shape[1],
        patch_size=eff_patch_size,
        stride=eff_stride,
    )
    total_patches = len(coords)
    num_val = int(total_patches * eff_val_ratio)

    rng = np.random.default_rng(seed)
    val_indices = set(rng.permutation(total_patches)[:num_val].tolist())

    for idx, (top, left) in enumerate(coords):
        hr_patch = train_region[top : top + eff_patch_size, left : left + eff_patch_size, :]
        record = make_multiscale_record(hr_patch)
        target_dir = val_dir if idx in val_indices else train_dir
        patch_path = target_dir / f"block_{spec.patch_prefix}_{idx + 1}.mat"
        savemat(patch_path, record)

    return {
        "dataset": spec.name,
        "output_dir": str(out_root),
        "bands": spec.expected_bands,
        "test_crops": len(test_crops),
        "test_shape": list(stacked_test["hr"].shape),
        "train_patches": total_patches - num_val,
        "val_patches": num_val,
        "patch_size": eff_patch_size,
        "stride": eff_stride,
        "seed": seed,
    }
