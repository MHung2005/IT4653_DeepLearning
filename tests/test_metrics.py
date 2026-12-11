"""Tests for PSNR and SSIM metric calculation and border cropping."""

import math

import pytest
import torch
from face_sr.metrics import calculate_psnr, calculate_psnr_ssim, calculate_ssim


def test_joint_metrics_keep_per_image_protocol():
    hr = torch.full((3, 3, 20, 24), 0.5)
    sr = hr.clone()
    sr[0, :, :4] = 4.0  # Only the cropped border differs.
    sr[1] = 1.0
    sr[2] = -3.0  # Must be clamped before measuring the error.

    (psnr_mean, psnr), (ssim_mean, ssim) = calculate_psnr_ssim(sr, hr, data_range=2.0)
    expected = [100.0, 10 * math.log10(4.0 / 0.25), 10 * math.log10(4.0 / 0.25)]
    assert psnr == pytest.approx(expected)
    assert psnr_mean == pytest.approx(sum(expected) / 3)
    assert ssim_mean == pytest.approx(sum(ssim) / 3)
    assert ssim == pytest.approx([
        calculate_ssim(prediction, target, data_range=2.0)[0]
        for prediction, target in zip(sr, hr)
    ], abs=1e-6)


def test_psnr_identical_images():
    img = torch.rand(2, 3, 256, 256)
    mean_psnr, per_img = calculate_psnr(img, img, crop_border=4)
    assert mean_psnr >= 99.0
    assert len(per_img) == 2


def test_psnr_monotonically_decreases_with_noise():
    hr = torch.rand(1, 3, 256, 256)
    sr_clean = hr.clone()
    sr_noisy1 = (hr + 0.05 * torch.randn_like(hr)).clamp(0.0, 1.0)
    sr_noisy2 = (hr + 0.20 * torch.randn_like(hr)).clamp(0.0, 1.0)

    p_clean, _ = calculate_psnr(sr_clean, hr, crop_border=4)
    p_noisy1, _ = calculate_psnr(sr_noisy1, hr, crop_border=4)
    p_noisy2, _ = calculate_psnr(sr_noisy2, hr, crop_border=4)

    assert p_clean > p_noisy1 > p_noisy2, f"PSNR should drop with noise: {p_clean}, {p_noisy1}, {p_noisy2}"


def test_psnr_border_crop_respects_boundary():
    hr = torch.zeros(1, 3, 256, 256)
    sr = torch.zeros(1, 3, 256, 256)
    # Put large distortion only in the 4-pixel border
    sr[..., :4, :] = 1.0
    sr[..., -4:, :] = 1.0
    sr[..., :, :4] = 1.0
    sr[..., :, -4:] = 1.0

    # With crop_border=4, the distorted border is omitted, so PSNR should be perfect
    p_cropped, _ = calculate_psnr(sr, hr, crop_border=4)
    assert p_cropped >= 99.0

    # Without crop_border (crop_border=0), PSNR reflects the border distortion
    p_uncropped, _ = calculate_psnr(sr, hr, crop_border=0)
    assert p_uncropped < 90.0


def test_ssim_identical_images():
    img = torch.rand(2, 3, 256, 256)
    mean_ssim, per_img = calculate_ssim(img, img, crop_border=4)
    assert mean_ssim >= 0.9999
    assert len(per_img) == 2


def test_ssim_monotonically_decreases_with_noise():
    hr = torch.rand(1, 3, 256, 256)
    sr_clean = hr.clone()
    sr_noisy1 = (hr + 0.05 * torch.randn_like(hr)).clamp(0.0, 1.0)
    sr_noisy2 = (hr + 0.20 * torch.randn_like(hr)).clamp(0.0, 1.0)

    s_clean, _ = calculate_ssim(sr_clean, hr, crop_border=4)
    s_noisy1, _ = calculate_ssim(sr_noisy1, hr, crop_border=4)
    s_noisy2, _ = calculate_ssim(sr_noisy2, hr, crop_border=4)

    assert s_clean > s_noisy1 > s_noisy2, f"SSIM should drop with noise: {s_clean}, {s_noisy1}, {s_noisy2}"


def test_ssim_border_crop_respects_boundary():
    hr = torch.zeros(1, 3, 256, 256)
    sr = torch.zeros(1, 3, 256, 256)
    # Distort border only
    sr[..., :4, :] = 1.0
    sr[..., -4:, :] = 1.0
    sr[..., :, :4] = 1.0
    sr[..., :, -4:] = 1.0

    s_cropped, _ = calculate_ssim(sr, hr, crop_border=4)
    assert s_cropped >= 0.9999

    s_uncropped, _ = calculate_ssim(sr, hr, crop_border=0)
    assert s_uncropped < 0.95


