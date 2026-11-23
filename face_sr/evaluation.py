"""Shared per-image inference and metric protocol for the 128→512 experiments."""

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from face_sr.metrics import LPIPSMetric, psnr_rgb, ssim_rgb


RGB_CROP_BORDER = 4


def bicubic(lr: torch.Tensor) -> torch.Tensor:
    """Upscale a CPU RGB tensor in [-1, 1] using the frozen Pillow baseline."""
    array = ((lr + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
    image = Image.fromarray(array, mode="RGB").resize((512, 512), Image.Resampling.BICUBIC)
    return torch.from_numpy(np.asarray(image).copy().transpose(2, 0, 1)).float() / 127.5 - 1


def rgb_image(tensor_01: torch.Tensor) -> Image.Image:
    """Render a scored [0, 1] tensor as an RGB image."""
    array = (tensor_01.detach().cpu().permute(1, 2, 0).numpy() * 255).round()
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


@dataclass(frozen=True)
class ScoredImage:
    metrics: dict[str, float]
    prediction: torch.Tensor
    target: torch.Tensor
    inference_ms: float
    metric_ms: float


def evaluate_sample(
    lr: torch.Tensor,
    hr: torch.Tensor,
    *,
    model: torch.nn.Module | None,
    device: torch.device,
    sample_id: str,
    lpips_metric: LPIPSMetric | None = None,
    non_blocking: bool = False,
    allow_perfect_psnr: bool = False,
) -> ScoredImage:
    """Run a single RGB pair with the shared crop, clamp and LPIPS policy.

    Call under inference_mode with the caller's evaluation mode already selected.
    Track A and synthetic smoke tests can accept +inf PSNR for an exact match.
    """
    on_cuda = device.type == "cuda"
    if model is not None and on_cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    if model is None:
        pred_raw = bicubic(lr)
        pred_device = None
    else:
        pred_device = model(lr[None].to(device, non_blocking=non_blocking))[0]
        if on_cuda:
            torch.cuda.synchronize()
        pred_raw = pred_device.cpu()
    inference_ms = (time.perf_counter() - started) * 1000

    if pred_raw.shape != hr.shape:
        raise ValueError(f"{sample_id}: output shape {pred_raw.shape} != HR {hr.shape}")
    if not torch.isfinite(pred_raw).all():
        raise FloatingPointError(f"{sample_id}: non-finite SR prediction")

    started = time.perf_counter()
    pred_01 = ((pred_raw + 1) / 2).clamp(0, 1)
    hr_01 = ((hr + 1) / 2).clamp(0, 1)
    psnr = psnr_rgb(pred_01, hr_01, crop=RGB_CROP_BORDER)
    ssim = ssim_rgb(pred_01, hr_01, crop=RGB_CROP_BORDER)
    metrics = {"psnr_rgb": psnr, "ssim_rgb": ssim}
    if lpips_metric is not None:
        lpips_pred = pred_01 if pred_device is None else ((pred_device + 1) / 2).clamp(0, 1)
        metrics["lpips"] = lpips_metric.score(lpips_pred, hr_01)
    if on_cuda:
        torch.cuda.synchronize()
    metric_ms = (time.perf_counter() - started) * 1000

    for name, value in metrics.items():
        if name == "psnr_rgb" and allow_perfect_psnr and value == math.inf:
            continue
        if not math.isfinite(value):
            raise FloatingPointError(f"{sample_id}: non-finite {name} ({value})")
    return ScoredImage(metrics, pred_01, hr_01, inference_ms, metric_ms)
