from src.losses.diffusion.structured_diffusion import StructuredDiffusionLoss
from src.losses.diffusion.structured_distillation import StructuredDistillationLoss, spectral_cosine_surrogate

__all__ = ["StructuredDiffusionLoss", "StructuredDistillationLoss", "spectral_cosine_surrogate"]
