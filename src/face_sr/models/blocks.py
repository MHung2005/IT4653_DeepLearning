"""Building blocks for Residual Face SR architectures."""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Residual block with optional spatial attention without batch normalization.

    When attention=False (baseline):
        R(F) = Conv3x3(C, C) -> ReLU -> Conv3x3(C, C)
        Output = F + residual_scale * R(F)

    When attention=True (Milestone B):
        R(F) = Conv3x3(C, C) -> ReLU -> Conv3x3(C, C)
        A(F) = Sigmoid(Conv3x3(C, 1)(R(F)))
        Output = F + residual_scale * (R(F) * A(F))
    """

    def __init__(
        self,
        channels: int = 48,
        residual_scale: float = 1.0,
        attention: bool = False,
    ):
        super().__init__()
        self.residual_scale = residual_scale
        self.attention = attention
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        if self.attention:
            self.attn_conv = nn.Conv2d(channels, 1, kernel_size=3, padding=1, bias=True)
            self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.conv2(self.relu(self.conv1(x)))
        if self.attention:
            attn_map = self.sigmoid(self.attn_conv(res))
            res = res * attn_map
        return x + self.residual_scale * res

