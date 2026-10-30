"""Metric implementations: PSNR and SSIM calculations with border cropping."""

import math
from typing import List, Tuple, Union
import torch
import torch.nn.functional as F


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
    assert sr.shape == hr.shape, f"Shape mismatch: sr {sr.shape} vs hr {hr.shape}"

    # Clamp predictions to valid range [0, 1]
    sr_clamped = sr.detach().clamp(0.0, data_range)
    hr_clamped = hr.detach().clamp(0.0, data_range)

    # Convert single image [3, H, W] to batch [1, 3, H, W]
    if sr_clamped.ndim == 3:
        sr_clamped = sr_clamped.unsqueeze(0)
        hr_clamped = hr_clamped.unsqueeze(0)

    # Apply border crop
    if crop_border > 0:
        h, w = sr_clamped.shape[-2:]
        assert h > 2 * crop_border and w > 2 * crop_border, (
            f"Image dimensions ({h}, {w}) too small for border crop {crop_border}"
        )
        sr_eval = sr_clamped[..., crop_border:-crop_border, crop_border:-crop_border]
        hr_eval = hr_clamped[..., crop_border:-crop_border, crop_border:-crop_border]
    else:
        sr_eval = sr_clamped
        hr_eval = hr_clamped

    batch_size = sr_eval.shape[0]
    psnr_list: List[float] = []

    for i in range(batch_size):
        diff = sr_eval[i] - hr_eval[i]
        mse = torch.mean(diff ** 2).item()
        if mse <= 1e-12:
            psnr = 100.0  # Perfect reconstruction representation
        else:
            psnr = 10.0 * math.log10((data_range ** 2) / mse)
        psnr_list.append(psnr)

    mean_psnr = sum(psnr_list) / len(psnr_list)
    return mean_psnr, psnr_list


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
    assert sr.shape == hr.shape, f"Shape mismatch: sr {sr.shape} vs hr {hr.shape}"

    sr_c = sr.detach().clamp(0.0, data_range)
    hr_c = hr.detach().clamp(0.0, data_range)

    if sr_c.ndim == 3:
        sr_c = sr_c.unsqueeze(0)
        hr_c = hr_c.unsqueeze(0)

    if crop_border > 0:
        h, w = sr_c.shape[-2:]
        assert h > 2 * crop_border and w > 2 * crop_border, (
            f"Image dimensions ({h}, {w}) too small for border crop {crop_border}"
        )
        sr_c = sr_c[..., crop_border:-crop_border, crop_border:-crop_border]
        hr_c = hr_c[..., crop_border:-crop_border, crop_border:-crop_border]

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


