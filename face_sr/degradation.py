"""Deterministic Track B face degradation pipeline (512x512 RGB HR -> 128x128 RGB LR)."""

from __future__ import annotations

import hashlib
import io
import math
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, __version__ as pillow_version


RECIPE_VERSION = "track_b_v1"
HR_SIZE = 512
LR_SIZE = 128
JPEG_SUBSAMPLING = 2  # Pillow 4:2:0

TRAIN_TIER_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("clean", 0.10),
    ("mild", 0.18),
    ("medium", 0.45),
    ("severe", 0.27),
)

TIER_SPECS: dict[str, dict[str, Any]] = {
    "mild": {
        "p_gblur": 0.50,
        "g_k": 7,
        "g_sigma": (0.4, 1.0),
        "p_mblur": 0.15,
        "m_ks": (3, 5),
        "p_mid_resize": 0.25,
        "mid_scale": (0.25, 0.45),
        "interp_names": ("BICUBIC", "BILINEAR", "LANCZOS"),
        "interp_probs": (0.50, 0.35, 0.15),
        "p_noise": 0.50,
        "noise_sigma": (1.0, 4.0),
        "p_jpeg": 0.60,
        "jpeg_q_low": 75,
        "jpeg_q_high_excl": 96,
    },
    "medium": {
        "p_gblur": 0.75,
        "g_k": 13,
        "g_sigma": (0.8, 2.0),
        "p_mblur": 0.25,
        "m_ks": (5, 7, 9),
        "p_mid_resize": 0.55,
        "mid_scale": (0.18, 0.40),
        "interp_names": ("BILINEAR", "BICUBIC", "LANCZOS", "BOX"),
        "interp_probs": (0.40, 0.35, 0.15, 0.10),
        "p_noise": 0.80,
        "noise_sigma": (3.0, 9.0),
        "p_jpeg": 0.85,
        "jpeg_q_low": 45,
        "jpeg_q_high_excl": 75,
    },
    "severe": {
        "p_gblur": 0.85,
        "g_k": 21,
        "g_sigma": (1.5, 3.2),
        "p_mblur": 0.35,
        "m_ks": (7, 9, 11, 13),
        "p_mid_resize": 0.80,
        "mid_scale": (0.125, 0.35),
        "interp_names": ("BILINEAR", "BICUBIC", "BOX", "NEAREST", "LANCZOS"),
        "interp_probs": (0.40, 0.25, 0.20, 0.10, 0.05),
        "p_noise": 0.90,
        "noise_sigma": (7.0, 16.0),
        "p_jpeg": 0.95,
        "jpeg_q_low": 25,
        "jpeg_q_high_excl": 45,
    },
}


def runtime_versions() -> dict[str, str]:
    """Return pinned runtime versions for recipe/manifest reproducibility checks."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__.split("+")[0],
        "torch_full": torch.__version__,
        "numpy": np.__version__,
        "pillow": pillow_version,
    }


def check_pinned_environment(
    expected_torch: str = "2.6.0",
    expected_numpy: str = "1.26.4",
    expected_pillow: str = "12.3.0",
) -> dict[str, str]:
    """Validate that runtime matches the exact Track B generation/training container."""
    versions = runtime_versions()
    mismatches = []
    if versions["torch"] != expected_torch:
        mismatches.append(f"torch=={versions['torch']} (expected {expected_torch})")
    if versions["numpy"] != expected_numpy:
        mismatches.append(f"numpy=={versions['numpy']} (expected {expected_numpy})")
    if versions["pillow"] != expected_pillow:
        mismatches.append(f"pillow=={versions['pillow']} (expected {expected_pillow})")
    if mismatches:
        raise RuntimeError(
            "Environment version mismatch against pinned Track B container: "
            + ", ".join(mismatches)
        )
    return versions


def derive_sample_seed(base_seed: int, epoch: int, image_id: str) -> int:
    """Derive a deterministic 64-bit seed from (base_seed, epoch, image_id) via SHA-256."""
    payload = f"{int(base_seed)}:{int(epoch)}:{image_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def make_gaussian_kernel_2d(k: int, sigma: float) -> torch.Tensor:
    """Build a normalized 2D isotropic Gaussian kernel of odd size k."""
    if k < 3 or k % 2 == 0:
        raise ValueError(f"Gaussian kernel size must be an odd integer >= 3, got {k}")
    if sigma <= 0.0:
        raise ValueError(f"Gaussian sigma must be positive, got {sigma}")
    r = (k - 1) // 2
    coords = np.arange(-r, r + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    k64 = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    k64 /= k64.sum()
    k32 = k64.astype(np.float32)
    k32 /= k32.sum()
    return torch.from_numpy(k32)


def make_motion_kernel_2d(k: int, angle_deg: float) -> torch.Tensor:
    """Build an anti-aliased linear motion blur PSF kernel of odd size k."""
    if k < 3 or k % 2 == 0:
        raise ValueError(f"Motion kernel size must be an odd integer >= 3, got {k}")
    r = (k - 1) // 2
    coords = np.arange(-r, r + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    theta = math.radians(angle_deg)
    ux, uy = math.cos(theta), math.sin(theta)
    proj = np.clip(xx * ux + yy * uy, -float(r), float(r))
    dist = np.hypot(xx - proj * ux, yy - proj * uy)
    k64 = np.maximum(0.0, 1.0 - dist)
    total = k64.sum()
    if total <= 0.0:
        k64[r, r] = 1.0
        total = 1.0
    k64 /= total
    k32 = k64.astype(np.float32)
    k32 /= k32.sum()
    return torch.from_numpy(k32)


def apply_reflect_conv2d(x_bchw: torch.Tensor, kernel_hw: torch.Tensor) -> torch.Tensor:
    """Convolve a 4D RGB tensor with a 2D kernel using reflect padding."""
    k = int(kernel_hw.shape[0])
    r = (k - 1) // 2
    padded = F.pad(x_bchw, (r, r, r, r), mode="reflect")
    weight = kernel_hw.to(dtype=x_bchw.dtype, device=x_bchw.device).view(1, 1, k, k).expand(3, 1, k, k)
    return F.conv2d(padded, weight, padding=0, groups=3)


def _select_train_tier(u: float) -> str:
    cumulative = 0.0
    for tier, weight in TRAIN_TIER_WEIGHTS[:-1]:
        cumulative += weight
        if u < cumulative:
            return tier
    return TRAIN_TIER_WEIGHTS[-1][0]


def _sample_resampling(rng: np.random.Generator, spec: dict[str, Any]) -> tuple[str, Image.Resampling]:
    name = str(rng.choice(spec["interp_names"], p=spec["interp_probs"]))
    return name, getattr(Image.Resampling, name)


def degrade_hr512_to_lr128_uint8(
    hr_512_rgb: Image.Image,
    base_seed: int,
    epoch: int,
    image_id: str,
    forced_tier: str | None = None,
    *,
    return_trace: bool = False,
) -> tuple[Image.Image, str] | tuple[Image.Image, str, dict[str, Any]]:
    """Apply Track B deterministic degradation from 512x512 RGB PIL image to 128x128 RGB uint8 PIL image."""
    if hr_512_rgb.mode != "RGB" or hr_512_rgb.size != (HR_SIZE, HR_SIZE):
        raise ValueError(
            f"Expected {HR_SIZE}x{HR_SIZE} RGB image, got mode={hr_512_rgb.mode}, size={hr_512_rgb.size}"
        )
    if forced_tier is not None and forced_tier not in {"clean", *TIER_SPECS.keys()}:
        raise ValueError(f"Unknown forced_tier: {forced_tier}")

    seed = derive_sample_seed(base_seed, epoch, image_id)
    rng = np.random.Generator(np.random.PCG64(seed))

    if forced_tier is None:
        tier = _select_train_tier(float(rng.random()))
    else:
        tier = forced_tier

    trace: dict[str, Any] = {
        "seed": seed,
        "base_seed": int(base_seed),
        "epoch": int(epoch),
        "image_id": image_id,
        "tier": tier,
    }

    if tier == "clean":
        lr_img = hr_512_rgb.resize((LR_SIZE, LR_SIZE), resample=Image.Resampling.BICUBIC)
        if return_trace:
            trace["resize"] = "BICUBIC_DIRECT"
            return lr_img, tier, trace
        return lr_img, tier

    spec = TIER_SPECS[tier]

    # CPU float32 [0.0, 255.0] for Stage 1 & Stage 2 spatial blur
    hr_np = np.asarray(hr_512_rgb, dtype=np.float32).copy()
    x = torch.from_numpy(hr_np.transpose(2, 0, 1)).unsqueeze(0)

    # 1. Isotropic Gaussian Blur on 512x512
    if float(rng.random()) < spec["p_gblur"]:
        sigma_g = float(rng.uniform(*spec["g_sigma"]))
        k_g = make_gaussian_kernel_2d(spec["g_k"], sigma_g)
        x = apply_reflect_conv2d(x, k_g)
        trace["gaussian_blur"] = {"k": spec["g_k"], "sigma": sigma_g}
    else:
        trace["gaussian_blur"] = None

    # 2. Anti-aliased Motion Blur on 512x512
    if float(rng.random()) < spec["p_mblur"]:
        k_m_size = int(rng.choice(spec["m_ks"]))
        angle_deg = float(rng.uniform(0.0, 180.0))
        k_m = make_motion_kernel_2d(k_m_size, angle_deg)
        x = apply_reflect_conv2d(x, k_m)
        trace["motion_blur"] = {"k": k_m_size, "angle_deg": angle_deg}
    else:
        trace["motion_blur"] = None

    # Clip & quantize to uint8 RGB before Pillow Resize
    img_np = np.clip(np.rint(x.squeeze(0).permute(1, 2, 0).numpy()), 0, 255).astype(np.uint8)
    img_pil = Image.fromarray(img_np, mode="RGB")

    # 3. Stochastic Resize to 128x128 with Pillow
    if float(rng.random()) < spec["p_mid_resize"]:
        scale_mid = float(rng.uniform(*spec["mid_scale"]))
        s_mid = int(round(HR_SIZE * scale_mid))
        interp1_name, interp1 = _sample_resampling(rng, spec)
        img_pil = img_pil.resize((s_mid, s_mid), resample=interp1)
        resize_trace: dict[str, Any] = {"mid_size": s_mid, "interp1": interp1_name}
    else:
        resize_trace = {"mid_size": None, "interp1": None}
    interp2_name, interp2 = _sample_resampling(rng, spec)
    img_pil = img_pil.resize((LR_SIZE, LR_SIZE), resample=interp2)
    resize_trace["interp2"] = interp2_name
    trace["resize"] = resize_trace

    # 4. Additive Gaussian Noise on 128x128 (Gaussian only in Track B v1)
    if float(rng.random()) < spec["p_noise"]:
        sigma_n = float(rng.uniform(*spec["noise_sigma"]))
        arr = np.asarray(img_pil, dtype=np.float32)
        noise = rng.normal(loc=0.0, scale=sigma_n, size=arr.shape).astype(np.float32)
        arr_uint8 = np.clip(np.rint(arr + noise), 0, 255).astype(np.uint8)
        img_pil = Image.fromarray(arr_uint8, mode="RGB")
        trace["gaussian_noise_sigma"] = sigma_n
    else:
        trace["gaussian_noise_sigma"] = None

    # 5. In-memory JPEG encode/decode (Pillow RGB->YCbCr default encoder path, subsampling=2 = 4:2:0)
    if float(rng.random()) < spec["p_jpeg"]:
        q = int(rng.integers(spec["jpeg_q_low"], spec["jpeg_q_high_excl"]))
        buf = io.BytesIO()
        img_pil.save(buf, format="JPEG", quality=q, subsampling=JPEG_SUBSAMPLING)
        buf.seek(0)
        with Image.open(buf) as decoded:
            decoded.load()
            img_pil = decoded.convert("RGB")
        trace["jpeg"] = {"quality": q, "subsampling": JPEG_SUBSAMPLING}
    else:
        trace["jpeg"] = None

    if return_trace:
        return img_pil, tier, trace
    return img_pil, tier


def to_model_tensor_11(rgb_uint8_img: Image.Image) -> torch.Tensor:
    """Convert RGB uint8 PIL image to float32 tensor in [-1, 1], shape (3, H, W)."""
    arr = np.asarray(rgb_uint8_img.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(arr.transpose(2, 0, 1)).float() / 127.5 - 1.0


def save_offline_lr_png(rgb_uint8_img: Image.Image, out_png_path: str | Path) -> None:
    """Atomically persist degraded 128x128 RGB uint8 image as lossless PNG."""
    dest = Path(out_png_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    rgb_uint8_img.save(tmp, format="PNG", compress_level=4)
    tmp.replace(dest)


def recipe_metadata(forced_tier: str | None = None, base_seed: int | None = None) -> dict[str, Any]:
    """Return full serializable recipe metadata documenting exact Track B parameters & versions."""
    return {
        "recipe_version": RECIPE_VERSION,
        "hr_size": HR_SIZE,
        "lr_size": LR_SIZE,
        "seed_derivation": "sha256('{base_seed}:{epoch}:{image_id}') little-endian uint64 + PCG64",
        "base_seed": base_seed,
        "forced_tier": forced_tier,
        "train_tier_weights": {name: w for name, w in TRAIN_TIER_WEIGHTS},
        "noise_model": "additive_gaussian_only_no_poisson",
        "blur_composition": "independent_gaussian_then_motion_blur_joint_defocus_and_motion",
        "jpeg_spec": {
            "library": "Pillow",
            "subsampling": JPEG_SUBSAMPLING,
            "subsampling_label": "4:2:0",
            "rgb_to_ycbcr": "Pillow JPEG encoder internal RAWMODE RGB->YCbCr",
            "offline_storage": "lossless RGB PNG",
        },
        "tier_specs": TIER_SPECS,
        "runtime_versions": runtime_versions(),
    }
