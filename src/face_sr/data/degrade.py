"""Shared image degradation, resizing, and augmentation routines."""

import random
from typing import Optional, Union
from PIL import Image, ImageOps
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

