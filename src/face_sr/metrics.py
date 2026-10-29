"""Metric implementations: PSNR calculation with border cropping."""

import math
from typing import List, Tuple, Union
import torch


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

