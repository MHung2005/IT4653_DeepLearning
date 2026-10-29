"""Building blocks for Residual Face SR architectures."""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Plain residual block without batch normalization.

    R(F) = Conv3x3(C, C) -> ReLU -> Conv3x3(C, C)
    Output = F + residual_scale * R(F)
    """

    def __init__(self, channels: int = 48, residual_scale: float = 1.0):
        super().__init__()
        self.residual_scale = residual_scale
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.conv2(self.relu(self.conv1(x)))
        return x + self.residual_scale * res

