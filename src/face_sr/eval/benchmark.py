"""Deterministic benchmark definitions, input generation, and protocol for SPARNetHD-style evaluation.

Provides frozen degradation presets (track_a, mild, medium, severe), deterministic
per-sample seeding, and evaluation helpers for model comparison on fixed validation subsets.
"""

import hashlib
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import torch

from face_sr.data.degrade import sparnethd_style_degrade, track_a_degrade
from face_sr.eval.sample_selection import select_deterministic_validation_ids

SPARNETHD_BENCHMARK_PRESETS: Dict[str, Optional[Dict[str, Any]]] = {
    "track_a": None,
    "sparnethd_mild": {
        "gaussian_blur_radius": [0.3, 0.8],
        "box_blur_radius": [0.5, 0.8],
        "median_blur_sizes": [3],
        "motion_blur_sizes": [3],
        "intermediate_size_range": [48, 64],
        "noise_sigma_range": [0.0, 2.0],
        "jpeg_quality_range": [80, 95],
    },
    "sparnethd_medium": {
        "gaussian_blur_radius": [0.8, 1.4],
        "box_blur_radius": [0.8, 1.4],
        "median_blur_sizes": [3, 5],
        "motion_blur_sizes": [3, 5],
        "intermediate_size_range": [40, 56],
        "noise_sigma_range": [2.0, 4.0],
        "jpeg_quality_range": [65, 80],
    },
    "sparnethd_severe": {
        "gaussian_blur_radius": [1.4, 2.0],
        "box_blur_radius": [1.4, 2.0],
        "median_blur_sizes": [5],
        "motion_blur_sizes": [5],
        "intermediate_size_range": [32, 44],
        "noise_sigma_range": [4.0, 6.0],
        "jpeg_quality_range": [50, 65],
    },
}


def derive_benchmark_seed(benchmark_seed: int, image_id: int, preset_name: str) -> int:
    """Deterministically derive a 32-bit unsigned integer seed for (seed, image_id, preset)."""
    token = f"sparnethd_benchmark_{benchmark_seed}_{image_id}_{preset_name}".encode("utf-8")
    return int(hashlib.sha256(token).hexdigest()[:8], 16)


def generate_benchmark_input(
    hr: torch.Tensor,
    image_id: int,
    preset_name: str,
    benchmark_seed: int = 42,
    lr_size: int = 64,
) -> torch.Tensor:
    """Generate a reproducible LR input tensor [3, lr_size, lr_size] in [0, 1] for a given preset.

    - "track_a": Standard tensor bicubic downsampling with antialiasing.
    - "sparnethd_mild", "sparnethd_medium", "sparnethd_severe":
      SPARNetHD-style synthetic degradation with strictly isolated deterministic RNG seeding.
    """
    if preset_name not in SPARNETHD_BENCHMARK_PRESETS:
        raise ValueError(f"Unknown benchmark preset: {preset_name}. Valid presets: {list(SPARNETHD_BENCHMARK_PRESETS.keys())}")

    if preset_name == "track_a":
        return track_a_degrade(hr, lr_size=lr_size)

    preset_config = SPARNETHD_BENCHMARK_PRESETS[preset_name]

    # Save RNG state to preserve calling environment's randomness
    py_state = random.getstate()
    torch_state = torch.get_rng_state()
    try:
        sample_seed = derive_benchmark_seed(benchmark_seed, int(image_id), preset_name)
        random.seed(sample_seed)
        torch.manual_seed(sample_seed)
        return sparnethd_style_degrade(hr, lr_size=lr_size, config=preset_config)
    finally:
        random.setstate(py_state)
        torch.set_rng_state(torch_state)


def get_or_create_benchmark_ids(
    manifest_path: str | Path,
    benchmark_json_path: Optional[str | Path] = None,
    seed: int = 42,
    num_samples: int = 256,
) -> Tuple[List[int], Dict[str, Any]]:
    """Retrieve or generate the frozen deterministic benchmark validation IDs.

    Selection is strictly model-agnostic, derived from:
      SHA-256(manifest_checksum + seed + image_id) ranking over validation split.
    """
    import json

    if benchmark_json_path is not None:
        p = Path(benchmark_json_path)
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data["selected_ids"], data

    selected_ids, metadata = select_deterministic_validation_ids(
        manifest_path=manifest_path,
        seed=seed,
        num_samples=num_samples,
    )

    metadata["benchmark_presets"] = list(SPARNETHD_BENCHMARK_PRESETS.keys())
    metadata["preset_configurations"] = SPARNETHD_BENCHMARK_PRESETS
    metadata["seed_formula"] = "int(hashlib.sha256(f'sparnethd_benchmark_{benchmark_seed}_{image_id}_{preset_name}'.encode()).hexdigest()[:8], 16)"

    if benchmark_json_path is not None:
        p = Path(benchmark_json_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    return selected_ids, metadata
