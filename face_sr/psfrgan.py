"""Project x4 adapter for the vendored official PSFRGAN architecture.

The pinned upstream sources now live in ``face_sr.models.psfrgan`` and are
imported as normal Python packages, so all three model families can coexist in
one process without the upstream top-level ``models``/``utils`` name clashes.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.psfrgan import ParseNet, PSFRGenerator, apply_norm


UPSTREAM_COMMIT = "ab853cdc4957abe254f2b8831cb7b01aed2f68d8"


def make_psfr_parse(upstream: str | Path | None = None) -> nn.Module:
    """Build ParseNet from the bundled model code (``upstream`` is ignored)."""
    del upstream
    return ParseNet(
        in_size=128,
        out_size=512,
        min_feat_size=16,
        base_ch=64,
        parsing_ch=19,
        res_depth=10,
        relu_type="LeakyReLU",
        norm_type="bn",
        ch_range=[32, 256],
    )


def make_psfr_generator(
    upstream: str | Path | None = None, *, max_ch: int = 1024,
    use_norm: str = "spectral_norm",
) -> nn.Module:
    """Build the PSFR generator from the bundled model code (``upstream`` is ignored)."""
    del upstream
    net = PSFRGenerator(
        3,
        3,
        in_size=512,
        out_size=512,
        min_feat_size=16,
        relu_type="LeakyReLU",
        parse_ch=19,
        ch_range=[32, max_ch],
        norm_type="spade",
    )
    apply_norm(net, use_norm)
    return net


class PSFRGANX4(nn.Module):
    """Project x4 adapter running frozen FPN on LR128 and SPADE generator on 512."""

    def __init__(self, parse_net: nn.Module, generator: nn.Module):
        super().__init__()
        self.parse_net = parse_net
        self.generator = generator
        for parameter in self.parse_net.parameters():
            parameter.requires_grad = False
        self.parse_net.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.parse_net.eval()
        return self

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        if lr.shape[-2:] != (128, 128):
            raise ValueError(f"Expected LR 128×128, got {lr.shape[-2:]}")
        with torch.no_grad():
            logits, _ = self.parse_net(lr)
            labels = logits.argmax(dim=1)
            parsing = F.one_hot(labels, num_classes=19).permute(0, 3, 1, 2).float()
        upsampled = F.interpolate(
            lr, size=(512, 512), mode="bicubic", align_corners=False
        ).clamp(-1, 1)
        return self.generator(upsampled, parsing)
