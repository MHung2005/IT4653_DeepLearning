"""Unit tests for evaluation precondition validation.

Ensures that evaluator enforces role separation, manifest checksum provenance,
training protocol equality, and test split integrity before running benchmarks.
Tests are self-contained and mock-based (no real checkpoints/datasets needed).
"""

import csv
from pathlib import Path
import pytest
import torch

from face_sr.data.manifest import compute_manifest_checksum
from tools.evaluate_milestone_d import validate_evaluation_preconditions


def create_mock_manifest(manifest_path: Path, num_test: int = 5, duplicate: bool = False) -> str:
    """Create a temporary manifest CSV and return its SHA-256 checksum."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(num_test):
        rows.append({"image_id": f"img_{i:04d}", "relative_hr_path": f"{i:04d}.png", "split": "test"})
    if duplicate:
        rows.append({"image_id": "img_0000", "relative_hr_path": "0000.png", "split": "test"})

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "relative_hr_path", "split"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    return compute_manifest_checksum(manifest_path)


def create_mock_checkpoint_pair(checksum: str):
    """Create mock baseline and attention checkpoint dictionaries."""
    shared_data_cfg = {
        "images_root": "data/CelebAMask-HQ/CelebA-HQ-img",
        "manifests_root": "data/splits",
    }
    shared_train_cfg = {
        "steps": 30000,
        "batch_size": 16,
        "optimizer": "adam",
        "lr": 0.0002,
        "amp": "bf16_auto",
    }
    shared_model_params = {
        "channels": 48,
        "num_blocks": 6,
        "residual_scale": 1.0,
    }

    base_ckpt = {
        "step": 30000,
        "seed": 42,
        "git_commit": "commit_base",
        "manifest_checksum": checksum,
        "train_time_seconds": 3890.0,
        "config": {
            "project_name": "base_proj",
            "seed": 42,
            "scale": 4,
            "data": shared_data_cfg.copy(),
            "train": shared_train_cfg.copy(),
            "model": {
                "name": "residual_small",
                "attention": False,
                **shared_model_params,
            },
        },
        "model_state_dict": {
            "head.weight": torch.zeros((48, 3, 3, 3)),
            "body.0.conv1.weight": torch.zeros((48, 48, 3, 3)),
            "tail.weight": torch.zeros((3, 48, 3, 3)),
        },
    }

    attn_ckpt = {
        "step": 30000,
        "seed": 42,
        "git_commit": "commit_attn",
        "manifest_checksum": checksum,
        "train_time_seconds": 5400.0,
        "config": {
            "project_name": "attn_proj",
            "seed": 42,
            "scale": 4,
            "data": shared_data_cfg.copy(),
            "train": shared_train_cfg.copy(),
            "model": {
                "name": "face_attn_sr",
                "attention": True,
                **shared_model_params,
            },
        },
        "model_state_dict": {
            "head.weight": torch.zeros((48, 3, 3, 3)),
            "body.0.conv1.weight": torch.zeros((48, 48, 3, 3)),
            "body.0.attn_conv.weight": torch.zeros((1, 2, 7, 7)),
            "tail.weight": torch.zeros((3, 48, 3, 3)),
        },
    }

    return base_ckpt, attn_ckpt


def test_validate_evaluation_preconditions_success(tmp_path: Path):
    """Verify that compliant checkpoints and manifest pass all preconditions."""
    manifest_path = tmp_path / "test_manifest.csv"
    checksum = create_mock_manifest(manifest_path, num_test=5)
    base_ckpt, attn_ckpt = create_mock_checkpoint_pair(checksum)

    info = validate_evaluation_preconditions(
        base_data=base_ckpt,
        attn_data=attn_ckpt,
        manifest_path=manifest_path,
        expected_test_images=5,
    )

    assert info["num_test_images"] == 5
    assert info["manifest_checksum"] == checksum
    assert info["seed"] == 42
    assert info["steps"] == 30000


def test_validate_role_separation(tmp_path: Path):
    """Verify failure when checkpoint attention roles or weights are inverted or violated."""
    manifest_path = tmp_path / "test_manifest.csv"
    checksum = create_mock_manifest(manifest_path, num_test=5)
    base_ckpt, attn_ckpt = create_mock_checkpoint_pair(checksum)

    # 1. Swapped checkpoints (passing attention as baseline)
    with pytest.raises(ValueError, match="Baseline checkpoint role violation"):
        validate_evaluation_preconditions(attn_ckpt, base_ckpt, manifest_path, expected_test_images=5)

    # 2. Baseline having attention weights
    base_with_attn_weights = create_mock_checkpoint_pair(checksum)[0]
    base_with_attn_weights["model_state_dict"]["body.0.attn_conv.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="Baseline checkpoint role violation.*contains attention weights"):
        validate_evaluation_preconditions(base_with_attn_weights, attn_ckpt, manifest_path, expected_test_images=5)

    # 3. Attention checkpoint missing attention weights
    attn_without_attn_weights = create_mock_checkpoint_pair(checksum)[1]
    del attn_without_attn_weights["model_state_dict"]["body.0.attn_conv.weight"]
    with pytest.raises(ValueError, match="Attention checkpoint role violation.*missing attention weights"):
        validate_evaluation_preconditions(base_ckpt, attn_without_attn_weights, manifest_path, expected_test_images=5)


def test_validate_manifest_checksum(tmp_path: Path):
    """Verify failure when manifest checksums mismatch between checkpoints or disk file."""
    manifest_path = tmp_path / "test_manifest.csv"
    checksum = create_mock_manifest(manifest_path, num_test=5)
    base_ckpt, attn_ckpt = create_mock_checkpoint_pair(checksum)

    # Checkpoint-checkpoint mismatch
    attn_mismatched = create_mock_checkpoint_pair(checksum)[1]
    attn_mismatched["manifest_checksum"] = "bad_checksum_123"
    with pytest.raises(ValueError, match="Manifest checksum mismatch between checkpoints"):
        validate_evaluation_preconditions(base_ckpt, attn_mismatched, manifest_path, expected_test_images=5)

    # Checkpoint-file mismatch
    base_bad_file, attn_bad_file = create_mock_checkpoint_pair("0000000000000000000000000000000000000000000000000000000000000000")
    with pytest.raises(ValueError, match="does not match actual manifest file SHA-256"):
        validate_evaluation_preconditions(base_bad_file, attn_bad_file, manifest_path, expected_test_images=5)


def test_validate_protocol_consistency(tmp_path: Path):
    """Verify failure when seed, steps, or training protocols differ between models."""
    manifest_path = tmp_path / "test_manifest.csv"
    checksum = create_mock_manifest(manifest_path, num_test=5)

    # 1. Seed mismatch
    base_ckpt, attn_ckpt = create_mock_checkpoint_pair(checksum)
    attn_ckpt["seed"] = 99
    with pytest.raises(ValueError, match="Seed mismatch between checkpoints"):
        validate_evaluation_preconditions(base_ckpt, attn_ckpt, manifest_path, expected_test_images=5)

    # 2. Step count mismatch
    base_ckpt, attn_ckpt = create_mock_checkpoint_pair(checksum)
    attn_ckpt["step"] = 15000
    with pytest.raises(ValueError, match="Step count mismatch between checkpoints"):
        validate_evaluation_preconditions(base_ckpt, attn_ckpt, manifest_path, expected_test_images=5)

    # 3. Training learning rate mismatch
    base_ckpt, attn_ckpt = create_mock_checkpoint_pair(checksum)
    attn_ckpt["config"]["train"]["lr"] = 0.001
    with pytest.raises(ValueError, match="Training protocol mismatch between checkpoints"):
        validate_evaluation_preconditions(base_ckpt, attn_ckpt, manifest_path, expected_test_images=5)

    # 4. Model backbone channels mismatch
    base_ckpt, attn_ckpt = create_mock_checkpoint_pair(checksum)
    attn_ckpt["config"]["model"]["channels"] = 64
    with pytest.raises(ValueError, match="Model backbone configuration mismatch"):
        validate_evaluation_preconditions(base_ckpt, attn_ckpt, manifest_path, expected_test_images=5)


def test_validate_test_split_integrity(tmp_path: Path):
    """Verify failure when test count does not match expected or contains duplicates."""
    # 1. Count mismatch (expected 10, got 5)
    manifest_path_5 = tmp_path / "manifest_5.csv"
    checksum_5 = create_mock_manifest(manifest_path_5, num_test=5)
    base_ckpt, attn_ckpt = create_mock_checkpoint_pair(checksum_5)
    with pytest.raises(ValueError, match="Test split count mismatch: expected 10 images, found 5"):
        validate_evaluation_preconditions(base_ckpt, attn_ckpt, manifest_path_5, expected_test_images=10)

    # 2. Duplicate IDs in test split
    manifest_path_dup = tmp_path / "manifest_dup.csv"
    checksum_dup = create_mock_manifest(manifest_path_dup, num_test=5, duplicate=True)
    base_ckpt_dup, attn_ckpt_dup = create_mock_checkpoint_pair(checksum_dup)
    with pytest.raises(ValueError, match="duplicate image IDs"):
        validate_evaluation_preconditions(base_ckpt_dup, attn_ckpt_dup, manifest_path_dup, expected_test_images=6)
