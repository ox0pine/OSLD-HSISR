from __future__ import annotations

import torch


def resolve_device(requested: str | torch.device | None = "auto") -> torch.device:
    if isinstance(requested, torch.device):
        return requested
    value = "auto" if requested is None else str(requested).lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cpu":
        return torch.device("cpu")
    if value.startswith("cuda"):
        if not torch.cuda.is_available():
            return torch.device("cpu")
        if value == "cuda":
            return torch.device("cuda")
        if not value.startswith("cuda:"):
            raise ValueError(f"Unsupported cuda device format: {requested}")
        try:
            device_index = int(value.split(":", maxsplit=1)[1])
        except ValueError as exc:
            raise ValueError(f"Invalid cuda device format: {requested}") from exc
        visible_cuda_count = int(torch.cuda.device_count())
        if not 0 <= device_index < visible_cuda_count:
            raise ValueError(f"Requested CUDA device {requested}, but only {visible_cuda_count} visible device(s) are available")
        return torch.device(value)
    raise ValueError(f"Unsupported device: {requested}")
