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


def test_resume_preserves_global_best_and_does_not_overwrite_with_lower_validation(tmp_path):
    """Verify that train_steps preserves initial_best_val_psnr=31.2564 across resume and lower validation."""
    from torch.utils.data import DataLoader, Dataset
    from face_sr.train import train_steps, save_checkpoint
    import json

    class DummyDataset(Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, idx):
            return {
                "lr": torch.zeros(3, 16, 16),
                "hr": torch.ones(3, 64, 64),
                "image_id": idx,
            }

    model = nn.Sequential(nn.Conv2d(3, 3, 3, padding=1), nn.Upsample(scale_factor=4))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.L1Loss()
    scheduler = WarmupCosineScheduler(optimizer, base_lr=1e-4, total_steps=6000, last_step=5000)

    train_loader = DataLoader(DummyDataset(), batch_size=2)
    val_loader = DataLoader(DummyDataset(), batch_size=2)

    # Pre-seed a best.pt representing the pilot at step 5000 with 31.2564 dB
    best_file = tmp_path / "best.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=5000,
        config={"seed": 42},
        save_path=best_file,
        val_psnr=31.2564,
        val_step=5000,
        best_val_psnr=31.2564,
        best_val_step=5000,
        scheduler=scheduler,
    )

    # Resume from step 5000 to 5002, validating at 5002.
    # The dummy output (all zeros) vs target (all ones) will produce very low PSNR (~5 dB)
    train_res = train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=5002,
        device=torch.device("cpu"),
        val_loader=val_loader,
        val_interval=2,
        checkpoint_interval=2,
        checkpoint_dir=tmp_path,
        start_step=5000,
        initial_best_val_psnr=31.2564,
        initial_best_val_step=5000,
        scheduler=scheduler,
        log_interval=1,
    )

    # The returned best metric must remain the carried-over 31.2564 dB at step 5000
    assert math.isclose(train_res["best_val_psnr"], 31.2564, abs_tol=1e-4)
    assert train_res["best_val_step"] == 5000

    # Verify best.pt was NOT overwritten by the lower validation at step 5002
    loaded_best = torch.load(best_file, map_location="cpu", weights_only=False)
    assert loaded_best["step"] == 5000
    assert math.isclose(loaded_best["best_val_psnr"], 31.2564, abs_tol=1e-4)

    # Verify train_metrics.jsonl recorded resume with correct best_val_psnr
    jsonl_path = tmp_path / "train_metrics.jsonl"
    assert jsonl_path.is_file()
    lines = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").strip().split("\n")]
    resume_records = [r for r in lines if r.get("event") == "resume"]
    assert len(resume_records) == 1
    assert math.isclose(resume_records[0]["best_val_psnr"], 31.2564, abs_tol=1e-4)
    assert resume_records[0]["best_val_step"] == 5000


def test_checkpoint_discovery_and_corrupted_fallback(tmp_path):
    """Verify discovery order, deep content validation, and graceful fallback on corrupted files."""
    from face_sr.train import find_latest_valid_checkpoint, validate_checkpoint_file, save_checkpoint

    primary_dir = tmp_path / "phase_e3_30k"
    pilot_dir = tmp_path / "pilot_5k"
    primary_dir.mkdir()
    pilot_dir.mkdir()

    model = nn.Linear(4, 4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = WarmupCosineScheduler(optimizer, base_lr=1e-3, total_steps=10000, last_step=5000)

    # 1. Pilot has valid last.pt (step 5000)
    pilot_last = pilot_dir / "last.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=5000,
        config={"seed": 42},
        save_path=pilot_last,
        scheduler=scheduler,
    )

    # When primary is empty, fallback finds pilot last.pt
    found_path, found_ckpt = find_latest_valid_checkpoint([primary_dir, pilot_dir])
    assert found_path == pilot_last
    assert found_ckpt["step"] == 5000

    # 2. Primary has a valid intermediate checkpoint at step 7500
    scheduler.last_step = 7500
    ckpt_7500 = primary_dir / "checkpoint_step_7500.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=7500,
        config={"seed": 42},
        save_path=ckpt_7500,
        scheduler=scheduler,
    )
    found_path, found_ckpt = find_latest_valid_checkpoint([primary_dir, pilot_dir])
    assert found_path == ckpt_7500
    assert found_ckpt["step"] == 7500

    # 3. Primary has a corrupted checkpoint at step 10000 (truncated byte file)
    ckpt_10000 = primary_dir / "checkpoint_step_10000.pt"
    ckpt_10000.write_bytes(b"CORRUPTED_TRUNCATED_PICKLE_DATA")

    # Primary also has an empty last.pt (0 bytes)
    empty_last = primary_dir / "last.pt"
    empty_last.write_bytes(b"")

    # Discovery must reject empty last.pt and corrupted 10000, falling back to 7500
    found_path, found_ckpt = find_latest_valid_checkpoint([primary_dir, pilot_dir])
    assert found_path == ckpt_7500
    assert found_ckpt["step"] == 7500

    # 4. Primary has a checkpoint with scheduler step mismatch (e.g. step=12500, scheduler step=5000)
    scheduler.last_step = 5000
    ckpt_12500 = primary_dir / "checkpoint_step_12500.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=12500,
        config={"seed": 42},
        save_path=ckpt_12500,
        scheduler=scheduler,  # step 5000 mismatch!
    )
    is_valid, _, reason = validate_checkpoint_file(ckpt_12500)
    assert not is_valid
    assert "scheduler last_step" in reason

    # Still safely falls back to 7500
    found_path, _ = find_latest_valid_checkpoint([primary_dir, pilot_dir])
    assert found_path == ckpt_7500

    # 5. Manifest checksum validation: missing or mismatching checksum must mark checkpoint invalid
    is_valid, _, reason = validate_checkpoint_file(ckpt_7500, expected_manifest_checksum="expected_sha256_hash")
    assert not is_valid
    assert "missing 'manifest_checksum'" in reason

    # Save with wrong checksum
    ckpt_wrong_chk = primary_dir / "checkpoint_step_15000.pt"
    scheduler.last_step = 15000
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=15000,
        config={"seed": 42},
        save_path=ckpt_wrong_chk,
        scheduler=scheduler,
        manifest_checksum="wrong_sha256",
    )
    is_valid, _, reason = validate_checkpoint_file(ckpt_wrong_chk, expected_manifest_checksum="expected_sha256_hash")
    assert not is_valid
    assert "Manifest checksum mismatch" in reason

    # Save with matching checksum
    ckpt_valid_chk = primary_dir / "checkpoint_step_17500.pt"
    scheduler.last_step = 17500
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=17500,
        config={"seed": 42},
        save_path=ckpt_valid_chk,
        scheduler=scheduler,
        manifest_checksum="expected_sha256_hash",
    )
    is_valid, _, reason = validate_checkpoint_file(ckpt_valid_chk, expected_manifest_checksum="expected_sha256_hash")
    assert is_valid
    assert reason == "OK"
