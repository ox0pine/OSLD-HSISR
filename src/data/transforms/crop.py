from __future__ import annotations

import torch


def crop_aligned_pair(
    hr: torch.Tensor,
    lr: torch.Tensor,
    patch_size: int | None,
    scale: int,
    mode: str = "random",
    index: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if patch_size is None:
        return hr, lr
    patch_size = int(patch_size)
    scale = int(scale)
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if patch_size % scale != 0:
        raise ValueError("patch_size must be divisible by scale")
    if hr.shape[-2] < patch_size or hr.shape[-1] < patch_size:
        raise ValueError(f"patch_size {patch_size} exceeds HR shape {tuple(hr.shape[-2:])}")
    lr_patch_size = patch_size // scale
    if lr.shape[-2] < lr_patch_size or lr.shape[-1] < lr_patch_size:
        raise ValueError(f"LR patch_size {lr_patch_size} exceeds LR shape {tuple(lr.shape[-2:])}")
    max_lr_top = lr.shape[-2] - lr_patch_size
    max_lr_left = lr.shape[-1] - lr_patch_size
    if mode == "random":
        lr_top = int(torch.randint(0, max_lr_top + 1, (1,)).item())
        lr_left = int(torch.randint(0, max_lr_left + 1, (1,)).item())
    elif mode == "indexed":
        lr_top = 0 if max_lr_top == 0 else (index * lr_patch_size) % (max_lr_top + 1)
        lr_left = 0 if max_lr_left == 0 else ((index * lr_patch_size) // max(1, max_lr_top + 1)) % (max_lr_left + 1)
    elif mode == "center":
        lr_top = max_lr_top // 2
        lr_left = max_lr_left // 2
    else:
        raise ValueError(f"Unsupported crop mode: {mode}")
    hr_top = lr_top * scale
    hr_left = lr_left * scale
    return (
        hr[..., hr_top : hr_top + patch_size, hr_left : hr_left + patch_size].contiguous(),
        lr[..., lr_top : lr_top + lr_patch_size, lr_left : lr_left + lr_patch_size].contiguous(),
    )
