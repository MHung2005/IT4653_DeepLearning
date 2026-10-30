"""Comprehensive tests for FaceSwinIR production training recipe.

Tests cover:
1. Optimizer configuration (Adam betas and weight decay).
2. WarmupCosineScheduler exact numerical learning rate schedule.
3. Scheduler state serialization and resume equivalence.
4. ModelEMA update formula on toy model.
5. ModelEMA non-floating buffer copying (integers and booleans).
6. Validation with EMA does not mutate online/raw model.
7. Best checkpoint selection driven by EMA PSNR.
8. Checkpoint round-trip across raw, EMA, optimizer, scheduler, and step.
9. Inference --weights auto|ema|raw state selection and validation.
10. Legacy checkpoint backward compatibility (graceful fallback).
11. Structured JSONL logging schema and resume event appending.
"""

import copy
import json
from pathlib import Path
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from face_sr.data.dataset import FaceSRDataset
from face_sr.ema import ModelEMA
from face_sr.inference import select_checkpoint_weights
from face_sr.losses import L1Loss
from face_sr.metrics import calculate_psnr
from face_sr.optim import WarmupCosineScheduler, build_optimizer, build_scheduler
from face_sr.train import load_checkpoint, save_checkpoint, train_steps
from tools.smoke_swinir import compare_optimizer_states


class ToyLinearModel(nn.Module):
    """Simple toy module for numerical verification."""

    def __init__(self, in_features: int = 4, out_features: int = 4):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features, bias=False)
        self.register_buffer("int_buffer", torch.tensor([1, 2, 3], dtype=torch.long))
        self.register_buffer("bool_buffer", torch.tensor([True, False, True], dtype=torch.bool))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class DummySRModel(nn.Module):
    """Small SR-like dummy model for training loop validation."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)
        self.upsample = nn.Upsample(scale_factor=4, mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsample(self.conv(x))


# 1. Adam betas and weight decay
def test_adam_betas_and_weight_decay_from_config():
    model = ToyLinearModel()
    train_cfg = {
        "lr": 0.0002,
        "optimizer": {
            "name": "adam",
            "betas": [0.9, 0.99],
            "weight_decay": 0.01,
        },
    }
    opt = build_optimizer(model, train_cfg)
    assert isinstance(opt, torch.optim.Adam)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0002)
    assert opt.param_groups[0]["betas"] == (0.9, 0.99)
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.01)

    # Legacy config string fallback
    legacy_cfg = {"lr": 0.0005, "optimizer": "adam"}
    legacy_opt = build_optimizer(model, legacy_cfg)
    assert legacy_opt.param_groups[0]["betas"] == (0.9, 0.999)
    assert legacy_opt.param_groups[0]["weight_decay"] == 0.0


# 2. Exact LR values at step 1, warmup boundary, cosine point, and final step
def test_lr_exact_values():
    model = ToyLinearModel()
    opt = torch.optim.Adam(model.parameters(), lr=0.0002)
    sched = WarmupCosineScheduler(
        optimizer=opt,
        base_lr=0.0002,
        total_steps=200000,
        warmup_steps=2000,
        min_lr=0.000001,
        last_step=0,
    )

    # Step 1: strictly warmup lr = base_lr * 1 / warmup_steps = 2e-4 / 2000 = 1e-7
    lr_1 = sched.get_lr_at_step(1)
    assert lr_1 == pytest.approx(1e-7, rel=1e-9)

    # Warmup boundary (step 2000): base_lr = 2e-4
    lr_2000 = sched.get_lr_at_step(2000)
    assert lr_2000 == pytest.approx(2e-4, rel=1e-9)

    # Cosine midpoint (step 101000): progress = (101000-2000)/(198000) = 0.5
    # cos(pi * 0.5) = 0 -> lr = min_lr + 0.5 * (base_lr - min_lr) * 1.0 = 1e-6 + 0.0000995 = 1.005e-4
    lr_mid = sched.get_lr_at_step(101000)
    assert lr_mid == pytest.approx(1.005e-4, rel=1e-7)

    # Final step (step 200000): min_lr = 1e-6
    lr_final = sched.get_lr_at_step(200000)
    assert lr_final == pytest.approx(1e-6, rel=1e-9)

    # Beyond total steps: clamps to min_lr
    lr_beyond = sched.get_lr_at_step(250000)
    assert lr_beyond == pytest.approx(1e-6, rel=1e-9)

    # Parameter validation
    with pytest.raises(ValueError):
        WarmupCosineScheduler(opt, base_lr=1e-3, total_steps=100, warmup_steps=150)
    with pytest.raises(ValueError):
        WarmupCosineScheduler(opt, base_lr=1e-3, total_steps=100, min_lr=2e-3)


# 3. Scheduler uninterrupted vs resumed produces exact same LR sequence
def test_scheduler_uninterrupted_vs_resumed():
    model = ToyLinearModel()
    opt_uninterrupted = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched_uninterrupted = WarmupCosineScheduler(
        opt_uninterrupted,
        base_lr=1e-3,
        total_steps=50,
        warmup_steps=10,
        min_lr=1e-5,
    )

    uninterrupted_lrs = []
    for s in range(1, 51):
        uninterrupted_lrs.append(sched_uninterrupted.get_last_lr()[0])
        sched_uninterrupted.step()

    # Resumed run: run for 20 steps, save, reload into new instance, run remaining 30 steps
    opt_resumed = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched_resumed = WarmupCosineScheduler(
        opt_resumed,
        base_lr=1e-3,
        total_steps=50,
        warmup_steps=10,
        min_lr=1e-5,
    )

    resumed_lrs = []
    for s in range(1, 21):
        resumed_lrs.append(sched_resumed.get_last_lr()[0])
        sched_resumed.step()

    saved_state = sched_resumed.state_dict()

    # Create new scheduler instance and restore state
    opt_reloaded = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched_reloaded = WarmupCosineScheduler(
        opt_reloaded,
        base_lr=1e-3,
        total_steps=50,
        warmup_steps=10,
        min_lr=1e-5,
    )
    sched_reloaded.load_state_dict(saved_state)

    for s in range(21, 51):
        resumed_lrs.append(sched_reloaded.get_last_lr()[0])
        sched_reloaded.step()

    assert len(resumed_lrs) == len(uninterrupted_lrs) == 50
    for idx, (lr_u, lr_r) in enumerate(zip(uninterrupted_lrs, resumed_lrs)):
        assert lr_u == pytest.approx(lr_r, rel=1e-12), f"LR mismatch at step {idx + 1}: {lr_u} vs {lr_r}"


# 4. EMA update matches mathematical formula on toy model
def test_ema_update_formula_toy_model():
    model = ToyLinearModel()
    with torch.no_grad():
        model.fc.weight.fill_(1.0)

    ema = ModelEMA(model, decay=0.9)
    # Online weight changes to 2.0
    with torch.no_grad():
        model.fc.weight.fill_(2.0)

    ema.update(model)
    # Expected: 0.9 * 1.0 + 0.1 * 2.0 = 1.1
    expected_step1 = torch.full_like(model.fc.weight, 1.1)
    assert torch.allclose(ema.ema_model.fc.weight, expected_step1, atol=1e-6)

    # Step 2 update with same online weights
    ema.update(model)
    # Expected: 0.9 * 1.1 + 0.1 * 2.0 = 0.99 + 0.2 = 1.19
    expected_step2 = torch.full_like(model.fc.weight, 1.19)
    assert torch.allclose(ema.ema_model.fc.weight, expected_step2, atol=1e-6)


# 5. Non-floating buffers are copied without averaging
def test_non_floating_buffer_copied_not_averaged():
    model = ToyLinearModel()
    ema = ModelEMA(model, decay=0.9)

    # Mutate online buffers
    with torch.no_grad():
        model.int_buffer.copy_(torch.tensor([100, 200, 300], dtype=torch.long))
        model.bool_buffer.copy_(torch.tensor([False, True, False], dtype=torch.bool))

    ema.update(model)

    assert ema.ema_model.int_buffer.dtype == torch.long
    assert torch.equal(ema.ema_model.int_buffer, torch.tensor([100, 200, 300], dtype=torch.long))
    assert ema.ema_model.bool_buffer.dtype == torch.bool
    assert torch.equal(ema.ema_model.bool_buffer, torch.tensor([False, True, False], dtype=torch.bool))


# 6. Validation with EMA does not alter the online raw model
def test_validation_ema_does_not_alter_raw_model(tmp_path):
    torch.manual_seed(42)
    model_a = DummySRModel()
    model_b = copy.deepcopy(model_a)

    opt_a = torch.optim.Adam(model_a.parameters(), lr=1e-3)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=1e-3)
    ema_b = ModelEMA(model_b, decay=0.9)

    dataset = FaceSRDataset(synthetic=True, synthetic_num_images=4, split="val")
    train_loader = DataLoader(dataset, batch_size=2, shuffle=False)
    val_loader = DataLoader(dataset, batch_size=2, shuffle=False)

    criterion = L1Loss()

    # Model A runs 1 optimizer step WITHOUT validation
    train_steps(
        model=model_a,
        train_loader=train_loader,
        optimizer=opt_a,
        criterion=criterion,
        total_steps=1,
        device=torch.device("cpu"),
        val_loader=None,
        config={"train": {"log_interval": 0}},
    )

    # Model B runs 1 optimizer step WITH EMA validation
    train_steps(
        model=model_b,
        train_loader=train_loader,
        optimizer=opt_b,
        criterion=criterion,
        total_steps=1,
        device=torch.device("cpu"),
        val_loader=val_loader,
        val_interval=1,
        checkpoint_dir=tmp_path,
        config={"train": {"ema": {"use_for_validation": True}, "log_interval": 0}},
        ema=ema_b,
    )

    # Assert all raw parameters of Model A == Model B
    for (name_a, p_a), (name_b, p_b) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert name_a == name_b
        assert torch.equal(p_a, p_b), f"Parameter {name_a} diverged due to EMA validation!"

    # Assert all buffers of Model A == Model B
    for (name_a, b_a), (name_b, b_b) in zip(model_a.named_buffers(), model_b.named_buffers()):
        assert name_a == name_b
        assert torch.equal(b_a, b_b), f"Buffer {name_a} diverged due to EMA validation!"

    assert model_b.training is True
    assert ema_b.ema_model.training is False


# 7. Best checkpoint is selected by EMA PSNR when EMA is enabled
def test_best_checkpoint_selected_by_ema_psnr(tmp_path):
    model = DummySRModel()
    # Fixed states strategy: Setting decay=1.0 ensures ema.update() performs:
    # ema = 1.0 * ema + 0.0 * raw = ema (EMA weights remain strictly constant).
    ema = ModelEMA(model, decay=1.0)

    # Set raw and EMA weights to produce controlled, distinct outputs
    with torch.no_grad():
        model.conv.weight.fill_(0.01)
        model.conv.bias.fill_(0.05)
        ema.ema_model.conv.weight.fill_(0.5)
        ema.ema_model.conv.bias.fill_(0.2)

    dataset = FaceSRDataset(synthetic=True, synthetic_num_images=4, split="val")
    val_loader = DataLoader(dataset, batch_size=4, shuffle=False)
    criterion = L1Loss()
    # Using lr=0.0 ensures optimizer.step() updates params by 0.0, keeping raw weights strictly constant.
    # Combined with decay=1.0, both raw and EMA weights are completely frozen across the training step,
    # guaranteeing that the validation PSNR measured inside train_steps matches the pre-step EMA PSNR bit-for-bit.
    opt = torch.optim.Adam(model.parameters(), lr=0.0)
    cfg = {"train": {"lr": 0.0, "ema": {"use_for_validation": True}, "log_interval": 0}}

    # Compute raw PSNR and EMA PSNR independently prior to train_steps
    raw_per_image = []
    ema_per_image = []
    with torch.no_grad():
        for batch in val_loader:
            v_lr = batch["lr"]
            v_hr = batch["hr"]
            _, r_pi = calculate_psnr(model(v_lr), v_hr, crop_border=4)
            _, e_pi = calculate_psnr(ema.ema_model(v_lr), v_hr, crop_border=4)
            raw_per_image.extend(r_pi)
            ema_per_image.extend(e_pi)

    independent_raw_psnr = sum(raw_per_image) / len(raw_per_image)
    independent_ema_psnr = sum(ema_per_image) / len(ema_per_image)

    # Assert they are distinct
    assert abs(independent_raw_psnr - independent_ema_psnr) > 0.5, (
        f"Raw and EMA PSNR are too close: {independent_raw_psnr} vs {independent_ema_psnr}"
    )

    # Run train_steps with validation
    train_steps(
        model=model,
        train_loader=val_loader,
        optimizer=opt,
        criterion=criterion,
        total_steps=1,
        device=torch.device("cpu"),
        val_loader=val_loader,
        val_interval=1,
        checkpoint_dir=tmp_path,
        config=cfg,
        ema=ema,
    )

    best_ckpt_path = tmp_path / "best.pt"
    assert best_ckpt_path.is_file()
    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)

    # Assert best checkpoint metric equals exact EMA PSNR within tight tolerance, and differs from raw PSNR
    assert best_ckpt["best_val_psnr"] == pytest.approx(independent_ema_psnr, abs=1e-5)
    assert best_ckpt["best_val_psnr"] != pytest.approx(independent_raw_psnr, abs=1e-2)
    assert "ema_state_dict" in best_ckpt


# 8. Checkpoint round-trip restores raw, EMA, optimizer, scheduler, and step
def test_checkpoint_roundtrip_all_states(tmp_path):
    torch.manual_seed(42)
    model = DummySRModel()
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, betas=(0.9, 0.99))
    sched = WarmupCosineScheduler(opt, base_lr=2e-4, total_steps=100, warmup_steps=10, min_lr=1e-6)
    ema = ModelEMA(model, decay=0.9)
    criterion = L1Loss()

    dataset = FaceSRDataset(synthetic=True, synthetic_num_images=4, split="val")
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    # Run 2 steps
    train_steps(
        model=model,
        train_loader=loader,
        optimizer=opt,
        criterion=criterion,
        total_steps=2,
        device=torch.device("cpu"),
        config={"train": {"log_interval": 0}},
        ema=ema,
        scheduler=sched,
    )

    ckpt_file = tmp_path / "roundtrip.pt"
    save_checkpoint(
        model=model,
        optimizer=opt,
        step=2,
        config={"test": True},
        save_path=ckpt_file,
        val_psnr=32.45,
        best_val_psnr=33.10,
        best_val_step=2,
        ema=ema,
        scheduler=sched,
    )

    # Save RNG state
    saved_rng = torch.get_rng_state()

    # Run uninterrupted step 3
    train_steps(
        model=model,
        train_loader=loader,
        optimizer=opt,
        criterion=criterion,
        total_steps=3,
        device=torch.device("cpu"),
        start_step=2,
        config={"train": {"log_interval": 0}},
        ema=ema,
        scheduler=sched,
    )

    # Restore into fresh instances
    torch.set_rng_state(saved_rng)
    model2 = DummySRModel()
    opt2 = torch.optim.Adam(model2.parameters(), lr=2e-4, betas=(0.9, 0.99))
    sched2 = WarmupCosineScheduler(opt2, base_lr=2e-4, total_steps=100, warmup_steps=10, min_lr=1e-6)
    ema2 = ModelEMA(model2, decay=0.9)

    ckpt_loaded = load_checkpoint(ckpt_file, model=model2, optimizer=opt2, ema=ema2, scheduler=sched2)
    assert ckpt_loaded["step"] == 2
    assert ckpt_loaded["best_val_psnr"] == 33.10
    assert ckpt_loaded["best_val_step"] == 2

    # Run resumed step 3 on the exact same batch
    train_steps(
        model=model2,
        train_loader=loader,
        optimizer=opt2,
        criterion=criterion,
        total_steps=3,
        device=torch.device("cpu"),
        start_step=2,
        config={"train": {"log_interval": 0}},
        ema=ema2,
        scheduler=sched2,
    )

    # Check raw weights match
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-7)

    # Check EMA weights match
    for p1, p2 in zip(ema.ema_model.parameters(), ema2.ema_model.parameters()):
        assert torch.allclose(p1, p2, atol=1e-7)

    # Check optimizer moments (exp_avg, exp_avg_sq) match
    opt1_state = opt.state_dict()["state"]
    opt2_state = opt2.state_dict()["state"]
    for p_idx in opt1_state:
        assert torch.allclose(opt1_state[p_idx]["exp_avg"], opt2_state[p_idx]["exp_avg"], atol=1e-7)
        assert torch.allclose(opt1_state[p_idx]["exp_avg_sq"], opt2_state[p_idx]["exp_avg_sq"], atol=1e-7)

    # Check scheduler step and LR match
    assert sched2.last_step == sched.last_step
    assert sched2.get_last_lr() == sched.get_last_lr()


# 9. Inference auto/ema/raw weight selection
def test_inference_weights_selection():
    raw_dict = {"fc.weight": torch.tensor([1.0])}
    ema_dict = {"fc.weight": torch.tensor([2.0])}

    ckpt_with_ema = {
        "model_state_dict": raw_dict,
        "ema_state_dict": ema_dict,
    }

    # auto mode -> selects ema
    weights, tag = select_checkpoint_weights(ckpt_with_ema, weights_mode="auto")
    assert tag == "ema"
    assert torch.equal(weights["fc.weight"], torch.tensor([2.0]))

    # raw mode -> selects raw
    weights, tag = select_checkpoint_weights(ckpt_with_ema, weights_mode="raw")
    assert tag == "raw"
    assert torch.equal(weights["fc.weight"], torch.tensor([1.0]))

    # ema mode -> selects ema
    weights, tag = select_checkpoint_weights(ckpt_with_ema, weights_mode="ema")
    assert tag == "ema"
    assert torch.equal(weights["fc.weight"], torch.tensor([2.0]))

    # ckpt without ema
    ckpt_without_ema = {"model_state_dict": raw_dict}
    weights, tag = select_checkpoint_weights(ckpt_without_ema, weights_mode="auto")
    assert tag == "raw"
    assert torch.equal(weights["fc.weight"], torch.tensor([1.0]))

    with pytest.raises(ValueError, match="does not contain 'ema_state_dict'"):
        select_checkpoint_weights(ckpt_without_ema, weights_mode="ema")

    with pytest.raises(ValueError, match="Invalid weights mode"):
        select_checkpoint_weights(ckpt_with_ema, weights_mode="unsupported")


# 10. Legacy checkpoint without EMA/scheduler loads gracefully
def test_legacy_checkpoint_fallback(tmp_path):
    model = DummySRModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    legacy_ckpt = {
        "step": 100,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "config": {"scale": 4},
    }
    legacy_path = tmp_path / "legacy.pt"
    torch.save(legacy_ckpt, legacy_path)

    reloaded_model = DummySRModel()
    reloaded_opt = torch.optim.Adam(reloaded_model.parameters(), lr=1e-3)
    reloaded_sched = WarmupCosineScheduler(reloaded_opt, base_lr=1e-3, total_steps=50, warmup_steps=5)
    reloaded_ema = ModelEMA(reloaded_model, decay=0.9)

    # Should not raise any exception, falling back gracefully
    ckpt_loaded = load_checkpoint(
        legacy_path,
        model=reloaded_model,
        optimizer=reloaded_opt,
        ema=reloaded_ema,
        scheduler=reloaded_sched,
    )
    assert ckpt_loaded["step"] == 100


# 11. Structured JSONL contains mandatory fields and appends on resume
def test_jsonl_logging_and_resume_append(tmp_path):
    model = DummySRModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = WarmupCosineScheduler(opt, base_lr=1e-3, total_steps=10, warmup_steps=2)
    ema = ModelEMA(model, decay=0.9)
    criterion = L1Loss()
    dataset = FaceSRDataset(synthetic=True, synthetic_num_images=4, split="val")
    loader = DataLoader(dataset, batch_size=2)

    # Run 2 steps with val_interval=1, log_interval=1
    train_steps(
        model=model,
        train_loader=loader,
        optimizer=opt,
        criterion=criterion,
        total_steps=2,
        device=torch.device("cpu"),
        val_loader=loader,
        val_interval=1,
        log_interval=1,
        checkpoint_dir=tmp_path,
        config={"train": {"ema": {"use_for_validation": True}, "log_interval": 1}},
        ema=ema,
        scheduler=sched,
    )

    jsonl_file = tmp_path / "train_metrics.jsonl"
    assert jsonl_file.is_file()

    with open(jsonl_file, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]

    # Filter by event
    train_records = [r for r in lines if r.get("event") == "train"]
    val_records = [r for r in lines if r.get("event") == "validation"]

    assert len(train_records) == 2
    assert len(val_records) == 2

    train_required_fields = {
        "event",
        "step",
        "train_loss",
        "learning_rate",
        "elapsed_train_seconds",
        "steps_per_second",
        "peak_gpu_memory_mb",
    }
    for r in train_records:
        assert train_required_fields.issubset(set(r.keys()))
        assert r["event"] == "train"

    val_required_fields = {
        "event",
        "step",
        "train_loss",
        "learning_rate",
        "val_psnr",
        "best_val_psnr",
        "best_val_step",
        "validation_weights",
        "elapsed_train_seconds",
        "peak_gpu_memory_mb",
    }
    for r in val_records:
        assert val_required_fields.issubset(set(r.keys()))
        assert r["event"] == "validation"
        assert r["validation_weights"] == "ema"
        assert r["peak_gpu_memory_mb"] is None  # CPU mode

    # Resume training for 1 more step
    train_steps(
        model=model,
        train_loader=loader,
        optimizer=opt,
        criterion=criterion,
        total_steps=3,
        device=torch.device("cpu"),
        val_loader=loader,
        val_interval=1,
        log_interval=1,
        checkpoint_dir=tmp_path,
        config={"train": {"ema": {"use_for_validation": True}, "log_interval": 1}},
        start_step=2,
        initial_best_val_psnr=val_records[-1]["best_val_psnr"],
        initial_best_val_step=val_records[-1]["best_val_step"],
        ema=ema,
        scheduler=sched,
    )

    with open(jsonl_file, "r", encoding="utf-8") as f:
        resumed_lines = [json.loads(line) for line in f if line.strip()]

    # Filter by event
    resume_records = [r for r in resumed_lines if r.get("event") == "resume"]
    assert len(resume_records) == 1
    assert resume_records[0]["resumed_from_step"] == 2

    resumed_train_records = [r for r in resumed_lines if r.get("event") == "train"]
    assert len(resumed_train_records) == 3
    assert resumed_train_records[-1]["step"] == 3

    resumed_val_records = [r for r in resumed_lines if r.get("event") == "validation"]
    assert len(resumed_val_records) == 3
    assert resumed_val_records[-1]["step"] == 3


# 12. Device-agnostic comparison of optimizer states
def test_compare_optimizer_states_device_agnostic():
    # Construct mock optimizer state with mixed step representations (scalar int vs 0-dim tensor)
    # and gradient-tracking tensors to verify .detach().cpu()
    t1 = torch.tensor([1.0, 2.0], requires_grad=True)
    t2 = torch.tensor([1.0, 2.0])
    sq1 = torch.tensor([3.0, 4.0], requires_grad=True)
    sq2 = torch.tensor([3.0, 4.0])

    state_ref = {
        "state": {
            0: {
                "step": torch.tensor(10, dtype=torch.int64),  # 0-dim tensor
                "exp_avg": t1,
                "exp_avg_sq": sq1,
            }
        }
    }
    state_res = {
        "state": {
            0: {
                "step": 10,  # plain int
                "exp_avg": t2,
                "exp_avg_sq": sq2,
            }
        }
    }

    max_avg_diff, max_sq_diff = compare_optimizer_states(state_ref, state_res)
    assert max_avg_diff == 0.0
    assert max_sq_diff == 0.0

    # Test detection of real differences
    state_res_diff = {
        "state": {
            0: {
                "step": 10,
                "exp_avg": torch.tensor([1.0, 2.05]),
                "exp_avg_sq": torch.tensor([3.0, 4.08]),
            }
        }
    }
    diff_avg, diff_sq = compare_optimizer_states(state_ref, state_res_diff)
    assert diff_avg == pytest.approx(0.05, abs=1e-6)
    assert diff_sq == pytest.approx(0.08, abs=1e-6)

    # Test step mismatch fails assertion
    state_step_mismatch = {
        "state": {
            0: {
                "step": 11,
                "exp_avg": t2,
                "exp_avg_sq": sq2,
            }
        }
    }
    with pytest.raises(AssertionError, match="Optimizer step mismatch"):
        compare_optimizer_states(state_ref, state_step_mismatch)
