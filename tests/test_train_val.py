"""Tests for training with validation loader and best.pt checkpoint selection."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from face_sr.config import load_config
from face_sr.data.dataset import FaceSRDataset
from face_sr.losses import L1Loss
from face_sr.models.registry import build_model
from face_sr.train import load_checkpoint, train_steps


def test_train_val_and_best_checkpoint(tmp_path):
    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = L1Loss()

    train_ds = FaceSRDataset(synthetic=True, synthetic_num_images=8, synthetic_split=True, split="train")
    val_ds = FaceSRDataset(synthetic=True, synthetic_num_images=8, synthetic_split=True, split="val")

    assert len(train_ds) == 6
    assert len(val_ds) == 2
    assert val_ds.augment is False, "Validation must not have augmentation enabled"

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

    ckpt_dir = tmp_path / "checkpoints"
    checkpoint_events = []
    results = train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=4,
        device=torch.device("cpu"),
        val_loader=val_loader,
        val_interval=2,
        checkpoint_dir=ckpt_dir,
        config=cfg,
        post_checkpoint_callback=lambda step, path: checkpoint_events.append((step, Path(path).name)),
    )

    assert results["final_step"] == 4
    assert results["best_val_psnr"] is not None
    assert (ckpt_dir / "best.pt").is_file(), "best.pt must be saved during validation"
    assert (ckpt_dir / "last.pt").is_file(), "last.pt must be saved at end of training"
    assert (ckpt_dir / "last.pt").read_bytes() == (ckpt_dir / "checkpoint_step_4.pt").read_bytes()
    assert checkpoint_events[-2:] == [(4, "checkpoint_step_4.pt"), (4, "last.pt")]

    # Verify best.pt loads properly and preserves optimizer step
    fresh_model = build_model(cfg)
    fresh_opt = torch.optim.Adam(fresh_model.parameters(), lr=1e-3)
    loaded = load_checkpoint(ckpt_dir / "best.pt", fresh_model, optimizer=fresh_opt)
    assert "model_state_dict" in loaded
    assert "optimizer_state_dict" in loaded
    assert loaded["step"] in [2, 4]
    assert loaded["best_val_psnr"] is not None
    assert loaded["val_psnr"] is not None


def test_resume_does_not_overwrite_better_checkpoint(tmp_path):
    from face_sr.train import save_checkpoint

    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = L1Loss()

    ckpt_dir = tmp_path / "resume_check"
    ckpt_dir.mkdir(parents=True)
    best_file = ckpt_dir / "best.pt"

    # Save an artificially high best checkpoint (e.g. 99.0 dB)
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=50,
        config=cfg,
        save_path=best_file,
        val_psnr=99.0,
        best_val_psnr=99.0,
    )

    train_ds = FaceSRDataset(synthetic=True, synthetic_num_images=8, synthetic_split=True, split="train")
    val_ds = FaceSRDataset(synthetic=True, synthetic_num_images=8, synthetic_split=True, split="val")
    train_loader = DataLoader(train_ds, batch_size=2)
    val_loader = DataLoader(val_ds, batch_size=2)

    # Resume with initial_best_val_psnr=99.0 for 2 steps (validation will be ~35 dB)
    train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=52,
        start_step=50,
        device=torch.device("cpu"),
        val_loader=val_loader,
        val_interval=2,
        checkpoint_dir=ckpt_dir,
        config=cfg,
        initial_best_val_psnr=99.0,
    )

    # Check that best.pt still has 99.0 dB and was NOT overwritten by the lower validation
    loaded_best = load_checkpoint(best_file, model)
    assert loaded_best["best_val_psnr"] == 99.0
    assert loaded_best["step"] == 50, "best.pt should not be overwritten by lower validation step"


def test_empty_validation_dataset_raises_error(tmp_path):
    import pytest

    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = L1Loss()

    train_ds = FaceSRDataset(synthetic=True, synthetic_num_images=4)
    train_loader = DataLoader(train_ds, batch_size=2)
    empty_val_loader = DataLoader([], batch_size=2)

    with pytest.raises(ValueError, match="Validation loader at step .* produced 0 samples"):
        train_steps(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            total_steps=2,
            device=torch.device("cpu"),
            val_loader=empty_val_loader,
            val_interval=2,
            checkpoint_dir=tmp_path,
        )


def test_periodic_checkpoint_does_not_falsely_claim_val_psnr(tmp_path):
    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = L1Loss()

    train_ds = FaceSRDataset(synthetic=True, synthetic_num_images=8, synthetic_split=True, split="train")
    val_ds = FaceSRDataset(synthetic=True, synthetic_num_images=8, synthetic_split=True, split="val")
    train_loader = DataLoader(train_ds, batch_size=2)
    val_loader = DataLoader(val_ds, batch_size=2)

    # Run for 30 steps with val_interval=20, checkpoint_interval=25
    train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=30,
        device=torch.device("cpu"),
        val_loader=val_loader,
        val_interval=20,
        checkpoint_interval=25,
        checkpoint_dir=tmp_path,
        config=cfg,
    )

    ckpt_25 = tmp_path / "checkpoint_step_25.pt"
    assert ckpt_25.is_file()

    loaded = load_checkpoint(ckpt_25, model)
    assert loaded["step"] == 25
    # Step 25 was not a validation step, so val_psnr at step 25 must be None
    assert loaded["val_psnr"] is None
    assert loaded["val_step"] is None
    # But it must accurately record that the most recent validation was at step 20
    assert loaded["last_val_step"] == 20
    assert loaded["last_val_psnr"] is not None
    assert loaded["best_val_step"] == 20
    assert loaded["best_val_psnr"] is not None

    # best.pt must retain the exact step and PSNR where it was evaluated
    best_ckpt = tmp_path / "best.pt"
    assert best_ckpt.is_file()
    best_loaded = load_checkpoint(best_ckpt, model)
    assert best_loaded["val_step"] == best_loaded["step"]
    assert best_loaded["val_psnr"] == best_loaded["best_val_psnr"]

