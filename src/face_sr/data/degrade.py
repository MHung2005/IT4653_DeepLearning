"""Shared image degradation, resizing, and augmentation routines."""

import random
from io import BytesIO
from typing import Any, Dict, Optional, Union
from PIL import Image, ImageFilter, ImageOps
import torch
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF


def load_hr_image(image_path: str, target_size: int = 256) -> torch.Tensor:
    """Load an image, handle EXIF orientation, convert to RGB float tensor [0, 1],

    and resize to [target_size, target_size] using torchvision tensor bicubic antialias.
    """
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        tensor = TF.to_tensor(img)  # [3, H, W] in [0, 1]

    if tensor.shape[-2:] != (target_size, target_size):
        tensor = TF.resize(
            tensor,
            [target_size, target_size],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
    return tensor.clamp(0.0, 1.0)


def track_a_degrade(hr: torch.Tensor, lr_size: int = 64) -> torch.Tensor:
    """Track A standard degradation: tensor bicubic downsampling with antialiasing."""
    lr = TF.resize(
        hr,
        [lr_size, lr_size],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    return lr.clamp(0.0, 1.0)


def sparnethd_style_degrade(
    hr: torch.Tensor,
    lr_size: int = 64,
    config: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Create a realistic LR training input from HR, inspired by SPARNetHD.

    Blur -> variable downsampling -> sensor noise -> JPEG -> resize to the
    model's fixed LR size. This is synthetic degradation, not a captured pair.
    Python and PyTorch RNGs are seeded by the DataLoader worker.
    """
    if hr.ndim != 3 or hr.shape[0] != 3:
        raise ValueError("Expected an RGB CHW HR tensor")
    if lr_size < 8:
        raise ValueError("lr_size must be at least 8")

    cfg = config or {}
    g_radius = cfg.get("gaussian_blur_radius", (0.3, 2.0))
    b_radius = cfg.get("box_blur_radius", (0.5, 2.0))
    m_sizes = cfg.get("median_blur_sizes", (3, 5))
    mot_sizes = cfg.get("motion_blur_sizes", (3, 5))
    size_range = cfg.get("intermediate_size_range", (max(8, lr_size // 2), lr_size))
    noise_range = cfg.get("noise_sigma_range", (0.0, 6.0))
    jpeg_range = cfg.get("jpeg_quality_range", (50, 95))

    image = TF.to_pil_image(hr.clamp(0.0, 1.0))
    blur_kind = random.choice(("gaussian", "box", "median", "motion"))
    if blur_kind == "gaussian":
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(g_radius[0], g_radius[1])))
    elif blur_kind == "box":
        image = image.filter(ImageFilter.BoxBlur(radius=random.uniform(b_radius[0], b_radius[1])))
    elif blur_kind == "median":
        image = image.filter(ImageFilter.MedianFilter(size=random.choice(m_sizes)))
    else:
        side = random.choice(mot_sizes)
        kernel = [0] * (side * side)
        for i in range(side):
            kernel[(side // 2) * side + i] = 1
        image = image.filter(ImageFilter.Kernel((side, side), kernel, scale=side))

    sampled_size = random.randint(size_range[0], size_range[1])
    image = image.resize((sampled_size, sampled_size), Image.Resampling.BICUBIC)
    lr = TF.to_tensor(image)
    noise_sigma = random.uniform(noise_range[0], noise_range[1]) / 255.0
    if noise_sigma > 0:
        lr = (lr + torch.randn_like(lr) * noise_sigma).clamp(0.0, 1.0)

    buffer = BytesIO()
    TF.to_pil_image(lr).save(buffer, format="JPEG", quality=random.randint(jpeg_range[0], jpeg_range[1]))
    buffer.seek(0)
    with Image.open(buffer) as jpeg_image:
        lr = TF.to_tensor(jpeg_image.convert("RGB"))
    if sampled_size != lr_size:
        lr = TF.resize(lr, [lr_size, lr_size], interpolation=InterpolationMode.BICUBIC, antialias=True)
    return lr.clamp(0.0, 1.0)


def bicubic_upsample(lr: torch.Tensor, hr_size: int = 256) -> torch.Tensor:
    """Shared bicubic upsampler used for baseline and model skip connection."""
    hr = TF.resize(
        lr,
        [hr_size, hr_size],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    return hr.clamp(0.0, 1.0)


def apply_train_augmentation(hr: torch.Tensor, p_flip: float = 0.5) -> torch.Tensor:
    """Apply horizontal flip only with probability p_flip.

    Strictly avoid 90/180/270 rotations to preserve aligned upright face geometry.
    """
    if random.random() < p_flip:
        return torch.flip(hr, dims=[-1])
    return hr

