"""Configuration loading and validation."""

from copy import deepcopy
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
    assert config["scale"] == 4, f"Scale must be 4, got {config['scale']}"
    assert config["input_size"] == 64, f"input_size must be 64, got {config['input_size']}"
    assert config["output_size"] == 256, f"output_size must be 256, got {config['output_size']}"
    assert config["data"]["augment_rotate_90"] is False, "augment_rotate_90 must be false for aligned faces"
    assert config["model"]["name"] in ["residual_small", "residual_matched", "face_attn_sr", "face_swinir"], (
        f"Unknown model name: {config['model']['name']}"
    )

