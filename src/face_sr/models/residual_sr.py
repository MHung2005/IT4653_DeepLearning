"""Residual Face Super-Resolution backbone (ResidualSmall)."""

import torch
import torch.nn as nn
from face_sr.data.degrade import bicubic_upsample
from face_sr.models.blocks import ResidualBlock


class ResidualSmall(nn.Module):
    """Residual baseline for 4x face super-resolution (64x64 -> 256x256)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        channels: int = 48,
        num_blocks: int = 6,
        residual_scale: float = 1.0,
        attention: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks
        self.residual_scale = residual_scale
        self.attention = attention

        # Shallow feature extraction
        self.head = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=True)

        # Residual trunk
        self.body = nn.Sequential(
            *[
                ResidualBlock(
                    channels=channels,
                    residual_scale=residual_scale,
                    attention=attention,
                )
                for _ in range(num_blocks)
            ]
        )
        self.body_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)

        # Upsampling stages (2x and 2x = 4x total)
        self.upsample1 = nn.Sequential(
            nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1, bias=True),
            nn.PixelShuffle(2),
            nn.PReLU(),
        )
        self.upsample2 = nn.Sequential(
            nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1, bias=True),
            nn.PixelShuffle(2),
            nn.PReLU(),
        )

        # Final reconstruction to RGB
        self.tail = nn.Conv2d(channels, out_channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Input: LR tensor [B, 3, 64, 64]
        Output: SR tensor [B, 3, 256, 256] (unclamped during training)
        """
        assert x.ndim == 4 and x.shape[1] == 3, f"Expected [B, 3, H, W], got {x.shape}"
        bicubic = bicubic_upsample(x, hr_size=x.shape[-1] * 4)

        feat_shallow = self.head(x)
        feat_deep = self.body_conv(self.body(feat_shallow))
        feat_long = feat_shallow + feat_deep

        feat_up = self.upsample1(feat_long)
        feat_up = self.upsample2(feat_up)
        out = self.tail(feat_up) + bicubic
        return out

