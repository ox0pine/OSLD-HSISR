from __future__ import annotations

from torch import Tensor


def flatten_grouped_tensor(tensor: Tensor) -> Tensor:
    if tensor.ndim != 5:
        raise ValueError(f"Expected 5D grouped tensor, got {tuple(tensor.shape)}")
    batch, groups, channels, height, width = tensor.shape
    return tensor.reshape(batch, groups * channels, height, width)


def unflatten_grouped_tensor(tensor: Tensor, groups: int, channels: int, tensor_name: str = "tensor") -> Tensor:
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D flattened tensor for {tensor_name}, got {tuple(tensor.shape)}")
    batch, flat_channels, height, width = tensor.shape
    expected = int(groups) * int(channels)
    if flat_channels != expected:
        raise ValueError(f"{tensor_name} channel mismatch: expected {expected}, got {flat_channels}")
    return tensor.reshape(batch, int(groups), int(channels), height, width)
