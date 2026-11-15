"""RGB image metrics for tensors in [0, 1]."""

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def psnr_rgb(pred: torch.Tensor, target: torch.Tensor, crop: int = 4) -> float:
    if crop:
        pred, target = pred[..., crop:-crop, crop:-crop], target[..., crop:-crop, crop:-crop]
    mse = torch.mean((pred - target) ** 2).item()
    return float("inf") if mse == 0 else -10.0 * math.log10(mse)


def ssim_rgb(pred: torch.Tensor, target: torch.Tensor, crop: int = 4) -> float:
    if crop:
        pred, target = pred[..., crop:-crop, crop:-crop], target[..., crop:-crop, crop:-crop]
    if pred.ndim == 3:
        pred, target = pred[None], target[None]
    coords = torch.arange(11, dtype=pred.dtype, device=pred.device) - 5
    gaussian = torch.exp(-coords.square() / (2 * 1.5**2))
    gaussian = gaussian / gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :])[None, None].expand(3, 1, 11, 11)
    conv = lambda x: F.conv2d(x, kernel, groups=3)
    mean_x, mean_y = conv(pred), conv(target)
    var_x = conv(pred * pred) - mean_x.square()
    var_y = conv(target * target) - mean_y.square()
    cov = conv(pred * target) - mean_x * mean_y
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mean_x * mean_y + c1) * (2 * cov + c2) /
             ((mean_x.square() + mean_y.square() + c1) * (var_x + var_y + c2)))
    return score.mean().item()


class LPIPSMetric:
    """Full-image LPIPS perceptual distance wrapper for [0, 1] RGB tensors."""

    def __init__(self, model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                 device: torch.device | str, config: dict):
        self.model = model
        self.device = torch.device(device)
        self.config = config

    def score(self, pred_01: torch.Tensor, target_01: torch.Tensor) -> float:
        if pred_01.shape != target_01.shape:
            raise ValueError(f"LPIPS shape mismatch: {pred_01.shape} != {target_01.shape}")
        if pred_01.ndim == 3:
            pred_01, target_01 = pred_01[None], target_01[None]
        elif pred_01.ndim != 4:
            raise ValueError(f"Expected 3D or 4D tensor for LPIPS, got {pred_01.ndim}D")
        pred_11 = pred_01.to(self.device) * 2.0 - 1.0
        target_11 = target_01.to(self.device) * 2.0 - 1.0
        with torch.inference_mode():
            value = self.model(pred_11, target_11)
        return float(value.mean().item())


def make_lpips_metric(
    net: str = "alex", version: str = "0.1", device: torch.device | str = "cpu"
) -> LPIPSMetric:
    import lpips

    target_device = torch.device(device)
    model = lpips.LPIPS(net=net, version=version).to(target_device).eval()
    if isinstance(model, nn.Module):
        for parameter in model.parameters():
            parameter.requires_grad = False
    config = {
        "library": "lpips",
        "library_version": getattr(lpips, "__version__", "unknown"),
        "net": net,
        "version": version,
        "input_range": "[-1, 1]",
        "crop_border": 0,
    }
    return LPIPSMetric(model, target_device, config)
