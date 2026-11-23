"""Project x4 adapter for the vendored HiFaceGAN generator."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.hifacegan.config import TrainOptions
from .models.hifacegan.networks.generator import HiFaceGANGenerator


UPSTREAM_COMMIT = "d7996608de9da325039ad71d6c73962941715d22"


class HiFaceGANX4(nn.Module):
    def __init__(self, generator: nn.Module):
        super().__init__()
        self.generator = generator

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        if lr.shape[-2:] != (128, 128):
            raise ValueError(f"Expected LR 128×128, got {lr.shape[-2:]}")
        upsampled = F.interpolate(lr, size=(512, 512), mode="bicubic",
                                  align_corners=False).clamp(-1, 1)
        return self.generator(upsampled)


@contextmanager
def per_image_batchnorm(model: nn.Module) -> Iterator[None]:
    """Opt into the validation variant without changing checkpoint state.

    Only BatchNorm uses statistics from the current image. All modules stay
    in eval mode and running stats and spectral-normalization buffers stay fixed.
    """
    if any(module.training for module in model.modules()):
        raise ValueError("Per-image BatchNorm requires the model to be in eval mode")
    batch_norms = [
        module for module in model.modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    ]
    if not batch_norms:
        raise ValueError("Model has no BatchNorm layers")

    def forward_for(module: nn.Module):
        def forward(x: torch.Tensor) -> torch.Tensor:
            if x.shape[0] != 1:
                raise ValueError(f"Per-image BatchNorm requires batch size 1, got {x.shape[0]}")
            return F.batch_norm(x, None, None, module.weight, module.bias, True, 0.0, module.eps)
        return forward

    # Restore the instance attribute exactly, including when contexts are nested.
    missing = object()
    originals = [(module, vars(module).get("forward", missing)) for module in batch_norms]
    try:
        for module in batch_norms:
            module.forward = forward_for(module)
        yield
    finally:
        for module, original in originals:
            if original is missing:
                vars(module).pop("forward", None)
            else:
                module.forward = original


def make_hifacegan(upstream: str | Path | None = None, *, ngf: int = 48) -> nn.Module:
    """Build the HiFaceGAN x4 generator from the bundled model code.

    ``upstream`` is accepted for backwards compatibility with older scripts and
    is ignored: the pinned upstream sources now live in ``face_sr.models.hifacegan``.
    """
    del upstream
    opt = TrainOptions()
    opt.ngf = ngf
    opt.is_test = False
    opt.train_phase = 3
    return HiFaceGANX4(HiFaceGANGenerator(opt))
