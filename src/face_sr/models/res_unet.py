"""Pre-upsampling Residual U-Net for 4x face super-resolution (FaceResUNet).

Pipeline:
    x [B, 3, H, W] --bicubic x4--> I_bic [B, 3, 4H, 4W]
    I_bic --head--> encoder (ResBlocks + stride-2 conv) --> bottleneck
          --> decoder (upsample + skip fusion + ResBlocks) --> tail
    out = tail(feat) + I_bic        (unclamped, compatible with L1 training)

With the default 4-level configuration and a 64x64 input, the encoder works at
256 -> 128 -> 64 -> 32 and the bottleneck sees 32x32 feature maps. No
BatchNorm is used; GroupNorm is optional.
"""

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from face_sr.data.degrade import bicubic_upsample
from face_sr.models.blocks import ResidualBlock

VALID_NORMS = ("none", "groupnorm")
VALID_SKIP_MODES = ("concat", "add")
VALID_UPSAMPLERS = ("pixelshuffle", "bilinear", "transpose")


class NormResidualBlock(nn.Module):
    """Residual block with GroupNorm: F + s * (Conv-GN-ReLU-Conv-GN)(F)."""

    def __init__(self, channels: int, num_groups: int = 8, residual_scale: float = 1.0):
        super().__init__()
        self.residual_scale = residual_scale
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(num_groups, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(num_groups, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.residual_scale * self.body(x)


def _make_stage(channels: int, num_blocks: int, norm: str, num_groups: int, residual_scale: float) -> nn.Sequential:
    if norm == "groupnorm":
        blocks = [NormResidualBlock(channels, num_groups, residual_scale) for _ in range(num_blocks)]
    else:
        # Reuse the shared no-norm residual block (no attention).
        blocks = [ResidualBlock(channels, residual_scale=residual_scale, attention=False) for _ in range(num_blocks)]
    return nn.Sequential(*blocks)


def _make_upsampler(in_ch: int, out_ch: int, mode: str) -> nn.Sequential:
    if mode == "pixelshuffle":
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, padding=1, bias=True),
            nn.PixelShuffle(2),
            nn.LeakyReLU(0.2, inplace=True),
        )
    if mode == "bilinear":
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
    if mode == "transpose":
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
    raise ValueError(f"Unsupported upsample mode '{mode}'. Valid options: {VALID_UPSAMPLERS}.")


class FaceResUNet(nn.Module):
    """Pre-upsampling residual U-Net with a global bicubic skip."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        upscale: int = 4,
        base_channels: int = 32,
        channel_mults: Sequence[int] = (1, 2, 4, 4),
        num_blocks: int = 2,
        bottleneck_blocks: int = 2,
        residual_scale: float = 1.0,
        norm: str = "none",
        num_groups: int = 8,
        skip_mode: str = "concat",
        upsample: str = "pixelshuffle",
        zero_init_tail: bool = False,
    ):
        super().__init__()
        if in_channels != out_channels:
            raise ValueError("FaceResUNet requires in_channels == out_channels for the global bicubic skip.")
        if len(channel_mults) < 2:
            raise ValueError("channel_mults must have at least 2 levels (one downsampling stage).")
        if norm not in VALID_NORMS:
            raise ValueError(f"Unsupported norm '{norm}'. Valid options: {VALID_NORMS}.")
        if skip_mode not in VALID_SKIP_MODES:
            raise ValueError(f"Unsupported skip_mode '{skip_mode}'. Valid options: {VALID_SKIP_MODES}.")
        if upsample not in VALID_UPSAMPLERS:
            raise ValueError(f"Unsupported upsample mode '{upsample}'. Valid options: {VALID_UPSAMPLERS}.")

        channels: List[int] = [int(base_channels * m) for m in channel_mults]
        if norm == "groupnorm" and any(c % num_groups != 0 for c in channels):
            raise ValueError(f"All level channels {channels} must be divisible by num_groups={num_groups}.")

        self.upscale = upscale
        self.base_channels = base_channels
        self.channel_mults = list(channel_mults)
        self.channels = channels
        self.num_blocks = num_blocks
        self.bottleneck_blocks = bottleneck_blocks
        self.norm = norm
        self.skip_mode = skip_mode
        self.upsample_mode = upsample
        self.num_down = len(channels) - 1
        self.size_divisor = 2 ** self.num_down

        def stage(c: int, n: int) -> nn.Sequential:
            return _make_stage(c, n, norm, num_groups, residual_scale)

        # Shallow conv on the pre-upsampled image.
        self.head = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1, bias=True)

        # Encoder: ResBlocks at level i, then stride-2 conv to level i+1.
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i in range(self.num_down):
            self.encoders.append(stage(channels[i], num_blocks))
            self.downs.append(
                nn.Sequential(
                    nn.Conv2d(channels[i], channels[i + 1], kernel_size=3, stride=2, padding=1, bias=True),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )

        self.bottleneck = stage(channels[-1], bottleneck_blocks)

        # Decoder: mirrored order, from the deepest level back to full resolution.
        self.ups = nn.ModuleList()
        self.fusions = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in reversed(range(self.num_down)):
            self.ups.append(_make_upsampler(channels[i + 1], channels[i], upsample))
            if skip_mode == "concat":
                self.fusions.append(nn.Conv2d(channels[i] * 2, channels[i], kernel_size=1, bias=True))
            else:
                self.fusions.append(nn.Identity())
            self.decoders.append(stage(channels[i], num_blocks))

        self.tail = nn.Conv2d(channels[0], out_channels, kernel_size=3, padding=1, bias=True)
        if zero_init_tail:
            nn.init.zeros_(self.tail.weight)
            nn.init.zeros_(self.tail.bias)

    def _pad_to_divisor(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        h, w = x.shape[-2:]
        pad_h = (self.size_divisor - h % self.size_divisor) % self.size_divisor
        pad_w = (self.size_divisor - w % self.size_divisor) % self.size_divisor
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x, pad_h, pad_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input: LR [B, 3, H, W] in [0, 1]. Output: SR [B, 3, 4H, 4W], unclamped."""
        assert x.ndim == 4 and x.shape[1] == 3, f"Expected [B, 3, H, W], got {x.shape}"
        assert x.shape[-2] == x.shape[-1], f"Expected a square face crop, got {tuple(x.shape[-2:])}"
        bicubic = bicubic_upsample(x, hr_size=x.shape[-1] * self.upscale)

        feat, pad_h, pad_w = self._pad_to_divisor(bicubic)
        feat = self.head(feat)

        skips: List[torch.Tensor] = []
        for encoder, down in zip(self.encoders, self.downs):
            feat = encoder(feat)
            skips.append(feat)
            feat = down(feat)

        feat = self.bottleneck(feat)

        for up, fusion, decoder in zip(self.ups, self.fusions, self.decoders):
            feat = up(feat)
            skip = skips.pop()
            if self.skip_mode == "concat":
                feat = fusion(torch.cat([feat, skip], dim=1))
            else:
                feat = feat + skip
            feat = decoder(feat)

        residual = self.tail(feat)
        if pad_h or pad_w:
            residual = residual[..., : residual.shape[-2] - pad_h, : residual.shape[-1] - pad_w]
        return residual + bicubic
