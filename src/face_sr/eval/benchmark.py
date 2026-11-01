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


def load_and_validate_frozen_benchmark(
    benchmark_json_path: str | Path,
    manifest_path: Optional[str | Path] = None,
    expected_seed: int = 42,
    expected_num_samples: int = 256,
    expected_split: str = "val",
    expected_presets: Optional[List[str]] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Strictly validate frozen benchmark definition file against manifest and expected parameters.

    Raises:
        FileNotFoundError: If benchmark JSON is not found.
        ValueError: If sample count, seed, split, manifest checksum, presets, or ID membership mismatch.
                    Strictly halts execution; NEVER silently regenerates an alternate list.
    """
    import json
    from face_sr.data.manifest import compute_manifest_checksum, load_manifest

    p = Path(benchmark_json_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Frozen benchmark definition file not found: {benchmark_json_path}. "
            "Benchmark definitions must be preserved and committed to git; auto-regeneration is forbidden."
        )

    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    selected_ids = data.get("selected_ids", [])
    if len(selected_ids) != expected_num_samples:
        raise ValueError(
            f"Frozen benchmark sample count mismatch! Expected {expected_num_samples}, found {len(selected_ids)} in {p}"
        )
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError(
            f"Duplicate IDs detected in frozen benchmark! Found {len(selected_ids)} total but only {len(set(selected_ids))} unique in {p}"
        )
    if data.get("num_selected") != expected_num_samples:
        raise ValueError(
            f"Frozen benchmark metadata 'num_selected' mismatch! Expected {expected_num_samples}, found {data.get('num_selected')}"
        )

    if data.get("seed") != expected_seed:
        raise ValueError(f"Frozen benchmark seed mismatch! Expected {expected_seed}, found {data.get('seed')}")

    if data.get("split") != expected_split:
        raise ValueError(f"Frozen benchmark split mismatch! Expected '{expected_split}', found '{data.get('split')}'")

    exp_presets = expected_presets or list(SPARNETHD_BENCHMARK_PRESETS.keys())
    if data.get("benchmark_presets") != exp_presets:
        raise ValueError(
            f"Frozen benchmark presets mismatch! Expected {exp_presets}, found {data.get('benchmark_presets')}"
        )

    stored_preset_configs = data.get("preset_configurations")
    if stored_preset_configs is not None:
        if stored_preset_configs != SPARNETHD_BENCHMARK_PRESETS:
            raise ValueError(
                f"Frozen benchmark preset_configurations mismatch! Stored: {stored_preset_configs}, Expected: {SPARNETHD_BENCHMARK_PRESETS}"
            )

    if manifest_path is not None:
        m_path = Path(manifest_path)
        if not m_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {m_path}")
        current_checksum = compute_manifest_checksum(m_path)
        stored_checksum = data.get("manifest_checksum")
        if stored_checksum != current_checksum:
            raise ValueError(
                f"Manifest checksum mismatch in frozen benchmark! File {p} specifies {stored_checksum}, "
                f"but {m_path} has {current_checksum}. Halting without regeneration."
            )

        manifest_rows = load_manifest(m_path)
        split_by_id = {int(r.image_id): r.split for r in manifest_rows}

        for img_id in selected_ids:
            if img_id not in split_by_id:
                raise ValueError(f"Benchmark image_id {img_id} does not exist in manifest {m_path}!")
            id_split = split_by_id[img_id]
            if id_split != expected_split:
                raise ValueError(
                    f"CRITICAL: Benchmark image_id {img_id} belongs to split '{id_split}', expected '{expected_split}'! "
                    "Benchmark must strictly contain validation samples only."
                )

        # Strictly verify exact ID list and ranking order from manifest + seed
        expected_ids, _ = select_deterministic_validation_ids(
            manifest_path=m_path,
            seed=expected_seed,
            num_samples=expected_num_samples,
        )
        if selected_ids != expected_ids:
            raise ValueError(
                f"Frozen benchmark IDs or ordering mismatch! The IDs in {p} do not match the exact "
                f"deterministic hash ranking order computed from manifest + seed={expected_seed}."
            )

    return selected_ids, data


validate_frozen_benchmark = load_and_validate_frozen_benchmark


def get_or_create_benchmark_ids(
    manifest_path: str | Path,
    benchmark_json_path: Optional[str | Path] = None,
    seed: int = 42,
    num_samples: int = 256,
    create_if_missing: bool = False,
) -> Tuple[List[int], Dict[str, Any]]:
    """Retrieve or generate the frozen deterministic benchmark validation IDs.

    When `benchmark_json_path` is specified and `create_if_missing` is False (default),
    this strictly validates the frozen definition and raises an error on any discrepancy.
    """
    import json

    if benchmark_json_path is not None:
        p = Path(benchmark_json_path)
        if p.is_file() or not create_if_missing:
            return load_and_validate_frozen_benchmark(
                benchmark_json_path=p,
                manifest_path=manifest_path,
                expected_seed=seed,
                expected_num_samples=num_samples,
                expected_split="val",
            )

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
