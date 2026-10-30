"""Model definitions and registry for Face SR."""

from face_sr.models.blocks import ResidualBlock
from face_sr.models.registry import build_model, count_trainable_parameters
from face_sr.models.residual_sr import ResidualSmall
from face_sr.models.swinir import FaceSwinIR

__all__ = [
    "FaceSwinIR",
    "ResidualBlock",
    "ResidualSmall",
    "build_model",
    "count_trainable_parameters",
]

