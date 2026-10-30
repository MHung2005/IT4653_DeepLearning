"""Synthetic smoke test for FaceSwinIR with warmup scheduler and EMA.

Exercises end-to-end training pipeline on deterministic synthetic fixtures:
forward, backward, optimizer step with custom betas, warmup_cosine scheduler,
ModelEMA updates, checkpoint saving, strict reloading, and rigorous resume equivalence
without touching real datasets or test splits.
"""

import argparse
import copy
import json
from pathlib import Path
import random
from typing import Any, Dict
import torch
from torch.utils.data import DataLoader

from face_sr.config import load_config
from face_sr.data.dataset import FaceSRDataset
from face_sr.ema import ModelEMA
from face_sr.losses import L1Loss
from face_sr.metrics import calculate_psnr
from face_sr.models.registry import build_model, count_trainable_parameters
from face_sr.optim import build_optimizer, build_scheduler
from face_sr.seed import seed_everything
from face_sr.train import load_checkpoint, save_checkpoint, setup_amp, train_steps


def compare_optimizer_states(
    ref_opt_state: Dict[str, Any],
    res_opt_state: Dict[str, Any],
) -> tuple[float, float]:
    """Device-agnostic comparison of optimizer states.

    Ensures both reference and resumed tensors are detached and moved to CPU
    before difference computation to avoid CUDA/CPU device mismatch errors.
    Returns (max_exp_avg_diff, max_exp_avg_sq_diff).
    """
    max_exp_avg_diff = 0.0
    max_exp_avg_sq_diff = 0.0
    ref_states = ref_opt_state.get("state", {})
    res_states = res_opt_state.get("state", {})

    for p_idx, ref_p_state in ref_states.items():
        res_p_state = res_states[p_idx]
        ref_step_val = (
            int(ref_p_state["step"].item())
            if isinstance(ref_p_state.get("step"), torch.Tensor)
            else int(ref_p_state.get("step", 0))
        )
        res_step_val = (
            int(res_p_state["step"].item())
            if isinstance(res_p_state.get("step"), torch.Tensor)
            else int(res_p_state.get("step", 0))
        )
        assert ref_step_val == res_step_val, (
            f"Optimizer step mismatch at param {p_idx}: ref={ref_step_val} vs res={res_step_val}"
        )
        if "exp_avg" in ref_p_state and "exp_avg" in res_p_state:
            ref_avg = ref_p_state["exp_avg"].detach().cpu()
            res_avg = res_p_state["exp_avg"].detach().cpu()
            diff_avg = (ref_avg - res_avg).abs().max().item()
            max_exp_avg_diff = max(max_exp_avg_diff, diff_avg)

        if "exp_avg_sq" in ref_p_state and "exp_avg_sq" in res_p_state:
            ref_avg_sq = ref_p_state["exp_avg_sq"].detach().cpu()
            res_avg_sq = res_p_state["exp_avg_sq"].detach().cpu()
            diff_sq = (ref_avg_sq - res_avg_sq).abs().max().item()
            max_exp_avg_sq_diff = max(max_exp_avg_sq_diff, diff_sq)

    return max_exp_avg_diff, max_exp_avg_sq_diff


def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic smoke test for FaceSwinIR with EMA and scheduler")
    parser.add_argument("--steps", type=int, default=20, help="Total number of optimizer steps (default: 20)")
    parser.add_argument("--num-images", type=int, default=4, help="Number of synthetic fixtures (default: 4)")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size (default: 2)")
    parser.add_argument("--out-dir", type=str, default="runs/phase_e_swinir_smoke", help="Output directory")
    parser.add_argument("--device", type=str, default=None, help="Device to use: 'cuda', 'cpu', or auto")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(42)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"=== Phase E2a: FaceSwinIR Production Recipe Synthetic Smoke Run ===")
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load config and build tiny model
    cfg = load_config("configs/face_swinir_tiny.yaml")
    cfg["train"]["batch_size"] = args.batch_size
    cfg["train"]["steps"] = args.steps
    cfg["train"]["scheduler"]["total_steps"] = args.steps
    cfg["train"]["scheduler"]["warmup_steps"] = max(1, args.steps // 10)
    cfg["train"]["log_interval"] = max(1, args.steps // 10)

    model = build_model(cfg).to(device)
    num_params = count_trainable_parameters(model)
    print(f"Model: {cfg['model']['name']}, Parameters: {num_params:,}")

    # 2. Synthetic datasets (pure synthetic tensors, NO real data accessed, NO test split)
    train_dataset = FaceSRDataset(
        synthetic=True,
        synthetic_num_images=args.num_images,
        split="train",
        augment_horizontal_flip=False,
    )
    val_dataset = FaceSRDataset(
        synthetic=True,
        synthetic_num_images=args.num_images,
        split="val",
        augment_horizontal_flip=False,
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Evaluate initial PSNR
    all_lrs = [item["lr"] for item in train_dataset]
    all_hrs = [item["hr"] for item in train_dataset]
    batch_lr = torch.stack(all_lrs, dim=0).to(device)
    batch_hr = torch.stack(all_hrs, dim=0).to(device)

    model.eval()
    with torch.no_grad():
        init_sr = model(batch_lr)
        init_psnr, _ = calculate_psnr(init_sr, batch_hr, crop_border=4)
    print(f"Initial Untrained Model PSNR: {init_psnr:.2f} dB")

    # 3. Build optimizer, scheduler, and EMA using production helpers
    optimizer = build_optimizer(model, cfg["train"])
    scheduler = build_scheduler(optimizer, cfg["train"])
    assert scheduler is not None, "Scheduler must be constructed"

    ema_decay = float(cfg["train"].get("ema", {}).get("decay", 0.9))
    ema = ModelEMA(model, decay=ema_decay, device=device)

    criterion = L1Loss()
    amp_enabled, amp_dtype, scaler = setup_amp("fp32" if device.type == "cpu" else "bf16_auto", device)

    # Leg 1: Run up to step (args.steps - 2)
    resume_gap = 2
    step_inter = max(1, args.steps - resume_gap)
    print(f"Running Leg 1: steps 0 -> {step_inter}...")
    res_leg1 = train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=step_inter,
        device=device,
        val_loader=val_loader,
        val_interval=step_inter,
        checkpoint_interval=step_inter,
        checkpoint_dir=out_dir,
        config=cfg,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        scaler=scaler,
        start_step=0,
        ema=ema,
        scheduler=scheduler,
    )

    inter_ckpt_path = out_dir / f"checkpoint_step_{step_inter}.pt"
    assert inter_ckpt_path.is_file(), f"Intermediate checkpoint missing: {inter_ckpt_path}"
    print(f"[OK] Saved intermediate checkpoint at step {step_inter}: {inter_ckpt_path}")

    # Inspect checkpoint content
    ckpt_raw = torch.load(inter_ckpt_path, map_location="cpu", weights_only=False)
    assert "model_state_dict" in ckpt_raw, "Checkpoint missing model_state_dict"
    assert "ema_state_dict" in ckpt_raw, "Checkpoint missing ema_state_dict"
    assert "optimizer_state_dict" in ckpt_raw, "Checkpoint missing optimizer_state_dict"
    assert "scheduler_state_dict" in ckpt_raw, "Checkpoint missing scheduler_state_dict"
    assert ckpt_raw["step"] == step_inter, f"Expected step {step_inter}, got {ckpt_raw['step']}"
    print(f"[OK] Checkpoint schema verified (raw, EMA, optimizer, scheduler, step={step_inter})")

    # Capture RNG states right after leg 1 completes (before uninterrupted continuation)
    saved_cpu_rng = torch.get_rng_state()
    saved_cuda_rng = torch.cuda.get_rng_state_all() if (torch.cuda.is_available() and device.type == "cuda") else None
    saved_py_rng = random.getstate()

    # Continue uninterrupted run to args.steps on the SAME model/optimizer/scheduler/ema
    print(f"Continuing uninterrupted reference run: steps {step_inter} -> {args.steps}...")
    res_ref = train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=args.steps,
        device=device,
        val_loader=val_loader,
        val_interval=args.steps,
        checkpoint_interval=args.steps,
        checkpoint_dir=out_dir / "ref",
        config=cfg,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        scaler=scaler,
        start_step=step_inter,
        ema=ema,
        scheduler=scheduler,
    )

    # Reference evaluation and snapshots
    model.eval()
    ema.ema_model.eval()
    with torch.no_grad():
        ref_raw_pred = model(batch_lr)
        ref_ema_pred = ema.ema_model(batch_lr)
        ref_ema_psnr, _ = calculate_psnr(ref_ema_pred, batch_hr, crop_border=4)

    ref_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    ref_ema_state = {k: v.cpu().clone() for k, v in ema.ema_model.state_dict().items()}
    ref_opt_state = copy.deepcopy(optimizer.state_dict())
    ref_last_step = scheduler.last_step
    ref_last_lr = scheduler.get_last_lr()[0]

    # Resume from intermediate checkpoint into fresh instances
    print(f"Resuming run from checkpoint: steps {step_inter} -> {args.steps} (resume {resume_gap} steps)...")
    resumed_model = build_model(cfg).to(device)
    resumed_opt = build_optimizer(resumed_model, cfg["train"])
    resumed_sched = build_scheduler(resumed_opt, cfg["train"])
    resumed_ema = ModelEMA(resumed_model, decay=ema_decay, device=device)

    load_checkpoint(
        inter_ckpt_path,
        model=resumed_model,
        optimizer=resumed_opt,
        scaler=scaler,
        ema=resumed_ema,
        scheduler=resumed_sched,
    )

    # Restore RNG states right before resumed continuation so DropPath/stochasticity matches exactly
    torch.set_rng_state(saved_cpu_rng)
    if saved_cuda_rng is not None and torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.set_rng_state_all(saved_cuda_rng)
    random.setstate(saved_py_rng)

    # Verify LR at the point of resume
    lr_at_resume = resumed_sched.get_lr_at_step(step_inter + 1)
    print(f"[OK] Resume LR at step {step_inter + 1}: {lr_at_resume:.8f}")

    res_resumed = train_steps(
        model=resumed_model,
        train_loader=train_loader,
        optimizer=resumed_opt,
        criterion=criterion,
        total_steps=args.steps,
        device=device,
        val_loader=val_loader,
        val_interval=args.steps,
        checkpoint_interval=args.steps,
        checkpoint_dir=out_dir,
        config=cfg,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        scaler=scaler,
        start_step=step_inter,
        ema=resumed_ema,
        scheduler=resumed_sched,
    )

    # 5. Rigorous Equivalence Verification
    tol = 1e-7 if device.type == "cpu" else 1e-4

    # (a) Raw model tensors comparison
    max_raw_diff = 0.0
    res_model_state = resumed_model.state_dict()
    for k, ref_t in ref_model_state.items():
        res_t = res_model_state[k].cpu()
        if ref_t.is_floating_point():
            diff = (ref_t - res_t).abs().max().item()
            max_raw_diff = max(max_raw_diff, diff)
        else:
            assert torch.equal(ref_t, res_t), f"Non-floating raw tensor mismatch for {k}"

    # (b) EMA tensors comparison
    max_ema_diff = 0.0
    res_ema_state = resumed_ema.ema_model.state_dict()
    for k, ref_t in ref_ema_state.items():
        res_t = res_ema_state[k].cpu()
        if ref_t.is_floating_point():
            diff = (ref_t - res_t).abs().max().item()
            max_ema_diff = max(max_ema_diff, diff)
        else:
            assert torch.equal(ref_t, res_t), f"Non-floating EMA tensor mismatch for {k}"

    # (c) Optimizer state comparison (step, exp_avg, exp_avg_sq)
    res_opt_state = resumed_opt.state_dict()
    max_exp_avg_diff, max_exp_avg_sq_diff = compare_optimizer_states(ref_opt_state, res_opt_state)

    # (d) Scheduler equivalence
    assert resumed_sched.last_step == ref_last_step, (
        f"Scheduler last_step mismatch: resumed={resumed_sched.last_step} vs ref={ref_last_step}"
    )
    assert abs(resumed_sched.get_last_lr()[0] - ref_last_lr) <= 1e-12, (
        f"Scheduler LR mismatch: resumed={resumed_sched.get_last_lr()[0]} vs ref={ref_last_lr}"
    )

    # (e) Output prediction and EMA PSNR comparison
    resumed_model.eval()
    resumed_ema.ema_model.eval()
    with torch.no_grad():
        res_raw_pred = resumed_model(batch_lr)
        res_ema_pred = resumed_ema.ema_model(batch_lr)
        res_ema_psnr, _ = calculate_psnr(res_ema_pred.detach().cpu(), batch_hr.detach().cpu(), crop_border=4)

    max_output_diff = (ref_raw_pred.detach().cpu() - res_raw_pred.detach().cpu()).abs().max().item()
    max_output_ema_diff = (ref_ema_pred.detach().cpu() - res_ema_pred.detach().cpu()).abs().max().item()
    ema_psnr_diff = abs(ref_ema_psnr - res_ema_psnr)

    # Strict assertion against tolerance
    assert max_raw_diff <= tol, f"Raw model max diff {max_raw_diff:.3e} exceeds tolerance {tol}"
    assert max_ema_diff <= tol, f"EMA model max diff {max_ema_diff:.3e} exceeds tolerance {tol}"
    assert max_exp_avg_diff <= tol, f"Optimizer exp_avg max diff {max_exp_avg_diff:.3e} exceeds {tol}"
    assert max_exp_avg_sq_diff <= tol, f"Optimizer exp_avg_sq max diff {max_exp_avg_sq_diff:.3e} exceeds {tol}"
    assert max_output_diff <= tol, f"Output pred max diff {max_output_diff:.3e} exceeds {tol}"
    assert max_output_ema_diff <= tol, f"Output EMA pred max diff {max_output_ema_diff:.3e} exceeds {tol}"
    assert ema_psnr_diff <= 1e-4, f"EMA PSNR diff {ema_psnr_diff:.4e} exceeds 1e-4"

    resume_equivalence_verified = True
    print(f"[OK] Resume equivalence verified strictly (all diffs <= {tol:.1e})")
    print(f"     Max Raw Tensor Diff      : {max_raw_diff:.3e}")
    print(f"     Max EMA Tensor Diff      : {max_ema_diff:.3e}")
    print(f"     Max Optimizer exp_avg    : {max_exp_avg_diff:.3e}")
    print(f"     Max Optimizer exp_avg_sq : {max_exp_avg_sq_diff:.3e}")
    print(f"     Max Output Pred Diff     : {max_output_diff:.3e}")
    print(f"     Ref EMA PSNR vs Res PSNR : {ref_ema_psnr:.4f} dB vs {res_ema_psnr:.4f} dB (diff: {ema_psnr_diff:.2e})")

    # Strict reload verification on final checkpoint
    final_ckpt_path = out_dir / "last.pt"
    assert final_ckpt_path.is_file(), f"Final checkpoint missing: {final_ckpt_path}"
    test_reload_model = build_model(cfg).to(device)
    test_reload_ema = ModelEMA(test_reload_model, decay=ema_decay, device=device)
    load_checkpoint(final_ckpt_path, model=test_reload_model, ema=test_reload_ema)

    test_reload_model.eval()
    resumed_model.eval()
    with torch.no_grad():
        out_live = resumed_model(batch_lr)
        out_reload = test_reload_model(batch_lr)
    assert torch.allclose(out_live, out_reload, atol=1e-5), "Reloaded model outputs mismatch"
    print(f"[OK] Strict reload verification passed for final checkpoint")

    # Check loss progression
    all_losses = res_leg1["losses"] + res_resumed["losses"]
    init_loss = all_losses[0]
    final_loss = all_losses[-1]
    print(f"Loss progression: Initial = {init_loss:.5f} -> Final = {final_loss:.5f}")
    assert torch.isfinite(torch.tensor(init_loss)), f"Initial loss is not finite: {init_loss}"
    assert torch.isfinite(torch.tensor(final_loss)), f"Final loss is not finite: {final_loss}"
    assert final_loss < init_loss * 1.5, "Loss did not exhibit stable training trend"

    # Check structured JSONL log
    jsonl_log = out_dir / "train_metrics.jsonl"
    assert jsonl_log.is_file(), f"train_metrics.jsonl not found at {jsonl_log}"
    with open(jsonl_log, "r", encoding="utf-8") as f:
        log_records = [json.loads(line) for line in f if line.strip()]

    events = [r.get("event") for r in log_records if "event" in r]
    assert "resume" in events, f"Resume event missing in {jsonl_log}"
    assert "train" in events, f"Train event missing in {jsonl_log}"
    assert "validation" in events, f"Validation event missing in {jsonl_log}"
    print(f"[OK] Structured training log verified ({len(log_records)} records, contains 'train', 'validation', 'resume')")

    peak_vram_mb = None
    if device.type == "cuda" and torch.cuda.is_available():
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)

    summary = {
        "status": "PASS",
        "device": str(device),
        "peak_vram_mb": peak_vram_mb,
        "model": cfg["model"]["name"],
        "parameters": num_params,
        "steps": args.steps,
        "step_inter": step_inter,
        "resume_gap": resume_gap,
        "initial_loss": round(float(init_loss), 6),
        "final_loss": round(float(final_loss), 6),
        "initial_psnr": round(float(init_psnr), 4),
        "ref_ema_psnr": round(float(ref_ema_psnr), 4),
        "res_ema_psnr": round(float(res_ema_psnr), 4),
        "ema_psnr_diff": round(float(ema_psnr_diff), 6),
        "max_raw_tensor_diff": float(max_raw_diff),
        "max_ema_tensor_diff": float(max_ema_diff),
        "max_optimizer_exp_avg_diff": float(max_exp_avg_diff),
        "max_optimizer_exp_avg_sq_diff": float(max_exp_avg_sq_diff),
        "max_output_pred_diff": float(max_output_diff),
        "checkpoint_path": str(final_ckpt_path),
        "reload_verified": True,
        "resume_equivalence_verified": resume_equivalence_verified,
        "real_data_accessed": False,
        "test_split_accessed": False,
    }
    summary_path = out_dir / "smoke_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved smoke summary: {summary_path}")

    report_path = out_dir / "gpu_smoke_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved GPU smoke report: {report_path}")
    print("=== Phase E2a Synthetic Smoke Test PASSED ===")


if __name__ == "__main__":
    main()
