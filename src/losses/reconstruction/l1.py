from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor


def reconstruction_l1(pred: Tensor, target: Tensor) -> Tensor:
    return F.l1_loss(pred, target)
