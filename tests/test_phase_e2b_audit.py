"""Unit tests for Phase E2b audit fixes and Phase E3 readiness."""

import math
from pathlib import Path
import pytest
import torch
import torch.nn as nn

from face_sr.data.manifest import compute_manifest_checksum, load_manifest
from face_sr.eval.bootstrap import compute_paired_bootstrap_ci
from face_sr.eval.sample_selection import select_deterministic_validation_ids
from face_sr.optim import WarmupCosineScheduler
from face_sr.train import load_checkpoint, setup_amp


def test_deterministic_sample_selection_reproducibility():
    """Verify that deterministic sample selection is 100% reproducible and model-agnostic."""
    manifest_path = Path("data/splits/manifest.csv")
    if not manifest_path.is_file():
        pytest.skip("Manifest file not found at data/splits/manifest.csv")

    # 1. Exact expected deterministic validation IDs
    expected_ids = [23047, 6152, 7523, 12812, 18303, 29584]
    selected_ids, meta = select_deterministic_validation_ids(
        manifest_path=manifest_path,
        seed=42,
        num_samples=6,
    )
    assert selected_ids == expected_ids, f"Expected {expected_ids}, got {selected_ids}"
    assert meta["num_selected"] == 6
    assert meta["seed"] == 42
    assert meta["split"] == "val"
    assert meta["total_val_candidates"] == 2993
    assert meta["selection_method"] == "deterministic_sha256_hash_ranking"

    # 2. Check reproducibility across multiple repeated calls
    selected_ids_2, _ = select_deterministic_validation_ids(
        manifest_path=manifest_path,
        seed=42,
        num_samples=6,
    )
    assert selected_ids == selected_ids_2

    # 3. Different seed produces different IDs
    selected_ids_seed43, _ = select_deterministic_validation_ids(
        manifest_path=manifest_path,
        seed=43,
        num_samples=6,
    )
    assert selected_ids != selected_ids_seed43

    # 4. Error conditions
    with pytest.raises(FileNotFoundError):
        select_deterministic_validation_ids("non_existent_manifest.csv")

    with pytest.raises(ValueError):
        select_deterministic_validation_ids(manifest_path, num_samples=100000)


def test_evaluator_strictly_uses_val_split_and_protects_test_split():
    """Verify that sample selection strictly selects from split='val' and never touches 'test'."""
    manifest_path = Path("data/splits/manifest.csv")
    if not manifest_path.is_file():
        pytest.skip("Manifest file not found at data/splits/manifest.csv")

    rows = load_manifest(manifest_path)
    val_ids = {int(r.image_id) for r in rows if r.split == "val"}
    test_ids = {int(r.image_id) for r in rows if r.split == "test"}
    train_ids = {int(r.image_id) for r in rows if r.split == "train"}

    selected_ids, _ = select_deterministic_validation_ids(manifest_path, seed=42, num_samples=6)

    # All selected IDs must belong strictly to val
    for s_id in selected_ids:
        assert s_id in val_ids, f"ID {s_id} is not in val split!"
        assert s_id not in test_ids, f"CRITICAL: ID {s_id} is in test split!"
        assert s_id not in train_ids, f"ID {s_id} is in train split!"


def test_bootstrap_ci_computation():
    """Verify statistical bootstrap confidence interval and win rate computation."""
    # 1. Constant positive delta
    deltas = [0.5] * 100
    ci = compute_paired_bootstrap_ci(deltas, seed=42, n_bootstrap=1000)
    assert ci["n_samples"] == 100
    assert math.isclose(ci["sample_mean"], 0.5, abs_tol=1e-4)
    assert math.isclose(ci["ci_lower"], 0.5, abs_tol=1e-4)
    assert math.isclose(ci["ci_upper"], 0.5, abs_tol=1e-4)
    assert ci["win_rate_pct"] == 100.0
    assert ci["wins"] == 100
    assert ci["losses"] == 0

    # 2. Known mixed distribution
    deltas_mixed = [1.0, -1.0, 2.0, -2.0, 0.5]
    ci_mixed = compute_paired_bootstrap_ci(deltas_mixed, seed=42, n_bootstrap=2000)
    assert ci_mixed["n_samples"] == 5
    assert ci_mixed["wins"] == 3
    assert ci_mixed["losses"] == 2
    assert ci_mixed["win_rate_pct"] == 60.0
    assert ci_mixed["ci_lower"] <= ci_mixed["sample_mean"] <= ci_mixed["ci_upper"]

    # 3. Empty list raises ValueError
    with pytest.raises(ValueError):
        compute_paired_bootstrap_ci([])


def test_idempotent_resume_scheduler_continuity_from_step_5000():
    """Verify that resuming from step 5,000 continues the 200,000-step cosine trajectory."""
    ckpt_path = Path("runs/phase_e2b/pilot_5k_b32/last.pt")
    if not ckpt_path.is_file():
        pytest.skip(f"Pilot checkpoint {ckpt_path} not found")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["step"] == 5000
    assert "scheduler_state_dict" in ckpt

    model = nn.Linear(10, 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002)
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        base_lr=0.0002,
        total_steps=200000,
        warmup_steps=2000,
        min_lr=1e-6,
    )

    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    assert scheduler.last_step == 5000
    assert scheduler.total_steps == 200000
    assert scheduler.warmup_steps == 2000

    # Check that learning rate is smoothly along the cosine decay curve
    lr_5000 = scheduler.get_lr_at_step(5000)
    expected_lr_5000 = 1e-6 + 0.5 * (2e-4 - 1e-6) * (1.0 + math.cos(math.pi * (5000 - 2000) / (200000 - 2000)))
    assert math.isclose(lr_5000, expected_lr_5000, rel_tol=1e-5)
    assert 0.0001998 < lr_5000 < 0.0002

    # Step to 5001 and verify continuity and monotonic decrease
    scheduler.step()
    assert scheduler.last_step == 5001
    lr_5001 = scheduler.get_last_lr()[0]
    assert lr_5001 < lr_5000, f"LR did not decrease after step 5000: {lr_5001} >= {lr_5000}"


def test_checkpoint_scaler_none_in_bf16():
    """Verify that in bf16 mode, scaler is None and checkpoint stores scaler_state_dict as None."""
    ckpt_path = Path("runs/phase_e2b/pilot_5k_b32/last.pt")
    if not ckpt_path.is_file():
        pytest.skip(f"Pilot checkpoint {ckpt_path} not found")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # In bfloat16 training, GradScaler is intentionally None/omitted
    assert ckpt.get("scaler_state_dict") is None

    # Test setup_amp behaviour on cpu and cuda
    amp_enabled, amp_dtype, scaler = setup_amp("bf16_auto", torch.device("cpu"))
    assert not amp_enabled
    assert scaler is None

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        amp_enabled, amp_dtype, scaler = setup_amp("bf16_auto", torch.device("cuda"))
        assert amp_enabled
        assert amp_dtype == torch.bfloat16
        assert scaler is None
