"""Configuration loading and validation."""

from copy import deepcopy
import math
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "project_name": "face_sr_x4",
    "seed": 42,
    "input_size": 64,
    "output_size": 256,
    "scale": 4,
    "data": {
        "images_root": None,
        "manifests_root": "data/splits",
        "masks_root": None,
        "hr_resize": "torchvision_tensor_bicubic_antialias",
        "lr_downsample": "torchvision_tensor_bicubic_antialias",
        "bicubic_upsample": "torchvision_tensor_bicubic_antialias",
        "augment_horizontal_flip": True,
        "augment_rotate_90": False,
        "train_degradation": "track_a",
        "track_a_probability": 0.2,
        "sparnet_hd": {
            "gaussian_blur_radius": [0.3, 2.0],
            "box_blur_radius": [0.5, 2.0],
            "median_blur_sizes": [3, 5],
            "motion_blur_sizes": [3, 5],
            "intermediate_size_range": [32, 64],
            "noise_sigma_range": [0.0, 6.0],
            "jpeg_quality_range": [50, 95],
        },
        "track_b": {
            "recipe_version": "v1_locked_final_only",
            "blur_sigma": 1.2,
            "noise_sigma_255": 5.0,
            "jpeg_quality": 50,
            "jpeg_backend": "pillow",
            "per_image_seed": "sha256_image_id_xor_global_seed",
            "use_for_training": False,
            "use_for_validation_or_selection": False,
        },
    },
    "model": {
        "name": "residual_small",
        "channels": 48,
        "num_blocks": 6,
        "residual_scale": 1.0,
        "target_max_trainable_parameters": 2000000,
    },
    "train": {
        "steps": 30000,
        "batch_size": 16,
        "optimizer": "adam",
        "lr": 0.0002,
        "amp": "bf16_auto",
        "val_interval": 1000,
        "checkpoint_interval": 1000,
        "num_workers": 4,
    },
    "metrics": {
        "psnr_ssim_rgb_crop_border": 4,
        "lpips_net": "alex",
        "arcface_model": None,
    },
    "profile": {
        "warmup_iters": 20,
        "measure_iters": 100,
    },
}


def deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge update dict into base dict."""
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and key in result and isinstance(result[key], dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load configuration from a YAML path, merged over DEFAULT_CONFIG."""
    config = deepcopy(DEFAULT_CONFIG)
    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        custom = load_yaml(path)
        config = deep_merge(config, custom)
    return config


def validate_config(config: Dict[str, Any]) -> None:
    """Validate core configuration assumptions."""
    def numeric_pair(value: Any) -> bool:
        return (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and all(type(item) in (int, float) and math.isfinite(item) for item in value)
        )

    assert config["scale"] == 4, f"Scale must be 4, got {config['scale']}"
    assert config["input_size"] == 64, f"input_size must be 64, got {config['input_size']}"
    assert config["output_size"] == 256, f"output_size must be 256, got {config['output_size']}"
    assert config["data"]["augment_rotate_90"] is False, "augment_rotate_90 must be false for aligned faces"
    if config["data"].get("train_degradation", "track_a") not in ("track_a", "sparnet_hd"):
        raise ValueError("data.train_degradation must be 'track_a' or 'sparnet_hd'")
    probability = float(config["data"].get("track_a_probability", 0.2))
    if not 0.0 <= probability <= 1.0:
        raise ValueError("data.track_a_probability must be in [0, 1]")

    if config["data"].get("train_degradation") == "sparnet_hd" or "sparnet_hd" in config["data"]:
        sp_cfg = config["data"].get("sparnet_hd", {})
        if not isinstance(sp_cfg, dict):
            raise ValueError("data.sparnet_hd must be a dictionary")

        g_rad = sp_cfg.get("gaussian_blur_radius", [0.3, 2.0])
        if not (numeric_pair(g_rad) and 0.0 <= g_rad[0] <= g_rad[1]):
            raise ValueError("data.sparnet_hd.gaussian_blur_radius must be [min, max] with 0 <= min <= max")

        b_rad = sp_cfg.get("box_blur_radius", [0.5, 2.0])
        if not (numeric_pair(b_rad) and 0.0 <= b_rad[0] <= b_rad[1]):
            raise ValueError("data.sparnet_hd.box_blur_radius must be [min, max] with 0 <= min <= max")

        m_sizes = sp_cfg.get("median_blur_sizes", [3, 5])
        if not (isinstance(m_sizes, (list, tuple)) and len(m_sizes) > 0 and all(type(s) is int and s >= 3 and s % 2 == 1 for s in m_sizes)):
            raise ValueError("data.sparnet_hd.median_blur_sizes must be a sequence of odd integers >= 3")

        mot_sizes = sp_cfg.get("motion_blur_sizes", [3, 5])
        if not (isinstance(mot_sizes, (list, tuple)) and len(mot_sizes) > 0 and all(type(s) is int and s in (3, 5) for s in mot_sizes)):
            raise ValueError("data.sparnet_hd.motion_blur_sizes must contain only 3 or 5 (Pillow Kernel limit)")

        lr_size = int(config.get("input_size", 64))
        i_range = sp_cfg.get("intermediate_size_range", [32, 64])
        if not (isinstance(i_range, (list, tuple)) and len(i_range) == 2 and all(type(s) is int for s in i_range) and 8 <= i_range[0] <= i_range[1] <= lr_size):
            raise ValueError(f"data.sparnet_hd.intermediate_size_range must be [min, max] with 8 <= min <= max <= {lr_size}")

        n_range = sp_cfg.get("noise_sigma_range", [0.0, 6.0])
        if not (numeric_pair(n_range) and 0.0 <= n_range[0] <= n_range[1] <= 255.0):
            raise ValueError("data.sparnet_hd.noise_sigma_range must be [min, max] with 0 <= min <= max <= 255")

        j_range = sp_cfg.get("jpeg_quality_range", [50, 95])
        if not (isinstance(j_range, (list, tuple)) and len(j_range) == 2 and all(type(q) is int for q in j_range) and 1 <= j_range[0] <= j_range[1] <= 100):
            raise ValueError("data.sparnet_hd.jpeg_quality_range must be [min, max] with 1 <= min <= max <= 100")
    assert config["model"]["name"] in ["residual_small", "residual_matched", "face_attn_sr", "face_swinir", "face_res_unet"], (
        f"Unknown model name: {config['model']['name']}"
    )
    if config["model"]["name"] == "face_res_unet":
        _validate_res_unet_config(config["model"])


def _validate_res_unet_config(model_cfg: Dict[str, Any]) -> None:
    """Validate FaceResUNet hyperparameters before the model is built."""
    base = model_cfg.get("base_channels", 32)
    if not (type(base) is int and base > 0):
        raise ValueError("model.base_channels must be a positive integer")

    mults = model_cfg.get("channel_mults", [1, 2, 4, 4])
    if not (
        isinstance(mults, (list, tuple))
        and len(mults) >= 2
        and all(type(m) is int and m > 0 for m in mults)
    ):
        raise ValueError("model.channel_mults must be a list of >= 2 positive integers")

    for key in ("num_blocks", "bottleneck_blocks"):
        value = model_cfg.get(key, 2)
        if not (type(value) is int and value >= 0):
            raise ValueError(f"model.{key} must be a non-negative integer")

    norm = model_cfg.get("norm", "none")
    if norm not in ("none", "groupnorm"):
        raise ValueError("model.norm must be 'none' or 'groupnorm' (BatchNorm is not supported)")
    if norm == "groupnorm":
        groups = model_cfg.get("num_groups", 8)
        if not (type(groups) is int and groups > 0 and all((base * m) % groups == 0 for m in mults)):
            raise ValueError("model.num_groups must divide base_channels * every channel_mult")

    if model_cfg.get("skip_mode", "concat") not in ("concat", "add"):
        raise ValueError("model.skip_mode must be 'concat' or 'add'")
    if model_cfg.get("upsample", "pixelshuffle") not in ("pixelshuffle", "bilinear", "transpose"):
        raise ValueError("model.upsample must be 'pixelshuffle', 'bilinear' or 'transpose'")

