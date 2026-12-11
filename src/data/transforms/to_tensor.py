from __future__ import annotations

import numpy as np
import torch


def hwc_to_chw_tensor(array: np.ndarray) -> torch.Tensor:
    if array.ndim != 3:
        raise ValueError(f"Expected HWC array with 3 dimensions, got shape {array.shape}")
    return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).contiguous().float()
