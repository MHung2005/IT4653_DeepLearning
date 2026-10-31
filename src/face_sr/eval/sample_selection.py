"""Deterministic validation sample selection for unbiased visual inspection."""

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

from face_sr.data.manifest import compute_manifest_checksum, load_manifest


def select_deterministic_validation_ids(
    manifest_path: str | Path,
    seed: int = 42,
    num_samples: int = 6,
) -> Tuple[List[int], Dict[str, Any]]:
    """Deterministically select a fixed subset of validation image IDs.

    The selection is strictly model-agnostic, depending solely on:
      1. manifest_checksum (SHA-256 of manifest.csv)
      2. seed (default: 42)
      3. image_id (sorted candidate pool in the validation split)

    Uses a deterministic SHA-256 hash rank to obtain a uniform pseudo-random
    permutation of all validation IDs.

    Returns:
        selected_ids: List of integer image IDs of length num_samples.
        metadata: Dictionary recording provenance and selection parameters.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    checksum = compute_manifest_checksum(manifest_path)
    rows = load_manifest(manifest_path)
    val_rows = [r for r in rows if r.split == "val"]

    if not val_rows:
        raise ValueError(f"No validation samples found in manifest {manifest_path}!")

    if len(val_rows) < num_samples:
        raise ValueError(
            f"Requested {num_samples} samples, but validation split only has {len(val_rows)} images."
        )

    # Sort validation candidate IDs numerically for initial deterministic baseline
    val_ids = sorted([int(r.image_id) for r in val_rows])

    # Compute deterministic hash-based ranking key for each ID
    def compute_rank_key(img_id: int) -> str:
        token = f"{checksum}_{seed}_{img_id}".encode("utf-8")
        return hashlib.sha256(token).hexdigest()

    # Sort candidate IDs by their deterministic hash key
    ranked_ids = sorted(val_ids, key=compute_rank_key)
    selected_ids = ranked_ids[:num_samples]

    metadata = {
        "selection_method": "deterministic_sha256_hash_ranking",
        "manifest_path": str(manifest_path),
        "manifest_checksum": checksum,
        "seed": seed,
        "split": "val",
        "total_val_candidates": len(val_ids),
        "num_selected": num_samples,
        "selected_ids": selected_ids,
    }

    return selected_ids, metadata
