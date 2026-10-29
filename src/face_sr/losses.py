"""Loss functions for Face Super-Resolution."""

import torch
import torch.nn as nn


class L1Loss(nn.Module):
    """Mean absolute error (L1) loss across batch, channels, and spatial dimensions."""

    def __init__(self):
        super().__init__()

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        assert sr.shape == hr.shape, f"Shape mismatch: sr {sr.shape} vs hr {hr.shape}"
        return torch.mean(torch.abs(sr - hr))

