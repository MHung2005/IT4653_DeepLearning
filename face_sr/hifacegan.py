"""Project x4 adapter for the author's HiFaceGAN generator."""

import hashlib
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


UPSTREAM_COMMIT = "d7996608de9da325039ad71d6c73962941715d22"
UPSTREAM_SHA256 = {
    "models/networks/generator.py": "c008d7d0f59488edc49b2eee8691e61c03946c09383c813f48ee67f007b4c22f",
    "models/networks/normalization.py": "2d640e1e85f2cff35982cff5a488f485567386055bc7346ad24e86213b3d3a64",
    "models/networks/architecture.py": "420a5403af9202f0178908354a54ca1556bbb735df85640d97db281eb62189a5",
    "models/networks/base_network.py": "52d078a9e6c97586a373708e9de8be57c0636c6ab02a5ae0f01d7c4140894b82",
}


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


def make_hifacegan(upstream: str | Path, *, ngf: int = 48) -> nn.Module:
    root = Path(upstream).resolve()
    for name, expected in UPSTREAM_SHA256.items():
        source = root / name
        if not source.is_file():
            raise FileNotFoundError(f"HiFaceGAN upstream missing at {root}; run tools/fetch_upstreams.py")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"HiFaceGAN upstream file differs from pinned version: {source}")
    if "models" in sys.modules:
        loaded = Path(sys.modules["models"].__file__ or "").resolve()
        if root not in loaded.parents:
            raise RuntimeError("A different upstream 'models' package is already loaded; use a separate process")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from options.config_hifacegan import TrainOptions
    from models.networks.generator import HiFaceGANGenerator

    opt = TrainOptions()
    opt.ngf = ngf
    opt.is_test = False
    opt.train_phase = 3
    return HiFaceGANX4(HiFaceGANGenerator(opt))
