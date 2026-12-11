"""Metric implementations: PSNR and SSIM calculations with border cropping."""

import math
from functools import lru_cache
from typing import List, Tuple
import torch
import torch.nn.functional as F


def _prepare_pair(
    sr: torch.Tensor, hr: torch.Tensor, crop_border: int, data_range: float
) -> tuple[torch.Tensor, torch.Tensor]:
    assert sr.shape == hr.shape, f"Shape mismatch: sr {sr.shape} vs hr {hr.shape}"
    if sr.ndim == 3:
        sr, hr = sr.unsqueeze(0), hr.unsqueeze(0)
    if crop_border > 0:
        h, w = sr.shape[-2:]
        assert h > 2 * crop_border and w > 2 * crop_border, (
            f"Image dimensions ({h}, {w}) too small for border crop {crop_border}"
        )
        border = slice(crop_border, -crop_border)
        sr, hr = sr[..., border, border], hr[..., border, border]
    return sr.detach().clamp(0.0, data_range), hr.detach().clamp(0.0, data_range)


def calculate_psnr(
    sr: torch.Tensor,
    hr: torch.Tensor,
    crop_border: int = 4,
    data_range: float = 1.0,
) -> Tuple[float, List[float]]:
    """Calculate Peak Signal-to-Noise Ratio (PSNR) in dB.

    Per Section 8.1 of IMPLEMENTATION_PLAN.md:
    - Inputs: RGB float tensors in [0, 1]
    - Clamped to [0, 1]
    - 4-pixel border crop on HR/SR
    - Per-image PSNR computed first, then mean across images
    - Specification: RGB, crop=4, data_range=1.0

    Args:
        sr: Super-resolved tensor [B, 3, H, W] or [3, H, W]
        hr: High-resolution ground truth tensor [B, 3, H, W] or [3, H, W]
        crop_border: Pixels to crop from each edge (default: 4)
        data_range: Dynamic range of input images (default: 1.0)

    Returns:
        mean_psnr: Float mean PSNR in dB
        per_image_psnrs: List of float PSNRs for each image
    """
    sr, hr = _prepare_pair(sr, hr, crop_border, data_range)
    return _psnr(sr, hr, data_range)


def _psnr(sr: torch.Tensor, hr: torch.Tensor, data_range: float) -> tuple[float, list[float]]:
    # Transfer one batch of MSE values instead of synchronizing per image on CUDA.
    squared_error = (sr - hr).square_()
    mse_per_image = squared_error.mean(dim=(1, 2, 3)).tolist()
    values = [
        100.0 if mse <= 1e-12 else 10.0 * math.log10(data_range**2 / mse)
        for mse in mse_per_image
    ]
    return sum(values) / len(values), values


@lru_cache(maxsize=16)
def _create_gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    """Create a 2D Gaussian filter window for SSIM computation."""
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g1d = g1d / g1d.sum()
    g2d = g1d.unsqueeze(1) * g1d.unsqueeze(0)
    window = g2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


def calculate_ssim(
    sr: torch.Tensor,
    hr: torch.Tensor,
    crop_border: int = 4,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> Tuple[float, List[float]]:
    """Calculate Structural Similarity Index (SSIM) per image and mean across batch.

    Args:
        sr: Super-resolved tensor [B, 3, H, W] or [3, H, W]
        hr: High-resolution ground truth tensor [B, 3, H, W] or [3, H, W]
        crop_border: Pixels to crop from each edge (default: 4)
        data_range: Dynamic range of input images (default: 1.0)
        window_size: Size of Gaussian window (default: 11)
        sigma: Standard deviation of Gaussian window (default: 1.5)

    Returns:
        mean_ssim: Float mean SSIM
        per_image_ssims: List of float SSIMs for each image
    """
    sr, hr = _prepare_pair(sr, hr, crop_border, data_range)
    return _ssim(sr, hr, data_range, window_size, sigma)


def calculate_psnr_ssim(
    sr: torch.Tensor, hr: torch.Tensor, crop_border: int = 4, data_range: float = 1.0
) -> tuple[tuple[float, list[float]], tuple[float, list[float]]]:
    """Calculate default PSNR and SSIM from the same prepared images."""
    sr, hr = _prepare_pair(sr, hr, crop_border, data_range)
    return _psnr(sr, hr, data_range), _ssim(sr, hr, data_range, window_size=11, sigma=1.5)


def _ssim(
    sr_c: torch.Tensor, hr_c: torch.Tensor, data_range: float, window_size: int, sigma: float
) -> tuple[float, list[float]]:
    channels = sr_c.shape[1]
    window = _create_gaussian_window(window_size, sigma, channels).to(sr_c.device, dtype=sr_c.dtype)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu1 = F.conv2d(sr_c, window, padding=window_size // 2, groups=channels)
    mu2 = F.conv2d(hr_c, window, padding=window_size // 2, groups=channels)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(sr_c * sr_c, window, padding=window_size // 2, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(hr_c * hr_c, window, padding=window_size // 2, groups=channels) - mu2_sq
    sigma12 = F.conv2d(sr_c * hr_c, window, padding=window_size // 2, groups=channels) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    per_image_ssim = ssim_map.mean(dim=[1, 2, 3]).tolist()
    mean_ssim = sum(per_image_ssim) / len(per_image_ssim)
    return mean_ssim, per_image_ssim
