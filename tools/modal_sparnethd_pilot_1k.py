"""Modal Runner for SPARNetHD Fine-Tuning Pilot (1,000 Steps) on NVIDIA A10G.

Features:
  - Fine-tunes FaceSwinIR on SPARNetHD-style degradation for exactly 1,000 steps.
  - Initialized strictly from E3 EMA checkpoint runs/phase_e3_30k/best.pt (step 30,000,
    SHA-256: 40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323).
  - Step 0 start with fresh optimizer, fresh cosine scheduler (total_steps=5000), and fresh EMA (decay=0.999).
  - Periodic checkpointing every 250 steps for resume durability.
  - Resumes from in-progress phase_e4_pilot_1k checkpoint if interrupted.
  - Guarded against duplicate submission and concurrent writes (max_containers=1).
  - Validation pass at step 1000 on full val split (2,993 images, Track A protocol).
  - Verifies strict reload of saved checkpoint.
  - Writes all outputs to /workspace/face_sr/runs/phase_e4_pilot_1k, preserving prior runs.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, Optional, Tuple

import modal
import torch
from torch.utils.data import DataLoader
import yaml

app = modal.App("face-sr-sparnethd-pilot-1k")

# Persistent Volumes
data_volume = modal.Volume.from_name("face-sr-data-v2", create_if_missing=True)
runs_volume = modal.Volume.from_name("face-sr-runs-v2", create_if_missing=True)

VOLUME_MOUNTS = {
    "/workspace/face_sr/data": data_volume,
    "/workspace/face_sr/runs": runs_volume,
}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.15.0",
        "torchvision==0.29.2",
        "pillow==13.0.0",
        "pyyaml>=6.0",
        "numpy>=1.22.0",
        "pandas>=1.5.0",
        "tqdm>=4.64.0",
    )
    .env({
        "PYTHONPATH": "/workspace/face_sr/src:/workspace/face_sr",
    })
    .workdir("/workspace/face_sr")
    .add_local_dir("src", remote_path="/workspace/face_sr/src")
    .add_local_dir("configs", remote_path="/workspace/face_sr/configs")
    .add_local_dir("tools", remote_path="/workspace/face_sr/tools")
    .add_local_file("pyproject.toml", remote_path="/workspace/face_sr/pyproject.toml")
)

EXPECTED_E3_SHA256 = "40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323"
EXPECTED_MANIFEST_SHA256 = "f970543de6a055815e41166c13e188d130d694433a02d3d69d2e232b7b9dfe40"


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=image,
    gpu="A10",
    cpu=8.0,
    volumes=VOLUME_MOUNTS,
    timeout=7200,  # 2 hours
    retries=modal.Retries(max_retries=2, backoff_coefficient=2.0),
    max_containers=1,
)
def pilot_1k_fn(git_commit: str = "", force: bool = False) -> Dict[str, Any]:
    """Execute 1,000-step pilot of SPARNetHD-style fine-tuning on A10G."""
    if git_commit:
        os.environ["FACE_SR_GIT_COMMIT"] = git_commit

    print("==================================================================")
    print("      Modal SPARNetHD-Style 1,000-Step Pilot on NVIDIA A10G       ")
    print("==================================================================")
    print(f" Timestamp:  {datetime.now(timezone.utc).isoformat()}")
    print(f" Git Commit: {git_commit or os.environ.get('FACE_SR_GIT_COMMIT', 'unknown')}")

    print("[Volume Sync] Reloading runs volume to refresh latest files...")
    runs_volume.reload()

    out_dir = Path("/workspace/face_sr/runs/phase_e4_pilot_1k")
    out_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / "pilot_1k_report.json"
    if report_path.is_file() and not force:
        with open(report_path, "r", encoding="utf-8") as f:
            prev_report = json.load(f)
        if prev_report.get("status") == "COMPLETED" and prev_report.get("training_summary", {}).get("final_step") == 1000:
            print(f"[CACHE] Prior completed 1,000-step pilot exists at {report_path}. Use force=True to rerun.")
            return prev_report

    return _run_pilot_1k(out_dir=out_dir, git_commit=git_commit)


def _scan_for_resume_checkpoint(out_dir: Path, expected_manifest_checksum: str) -> Optional[Tuple[Path, Dict[str, Any]]]:
    """Check if an in-progress checkpoint exists in the pilot directory."""
    candidates = []
    last_pt = out_dir / "last.pt"
    if last_pt.is_file():
        candidates.append(last_pt)
    for p in sorted(out_dir.glob("checkpoint_step_*.pt"), reverse=True):
        if p not in candidates:
            candidates.append(p)

    for cand in candidates:
        try:
            ckpt = torch.load(cand, map_location="cpu", weights_only=False)
            step = ckpt.get("step", 0)
            ckpt_manifest = ckpt.get("manifest_checksum")
            if step > 0 and (ckpt_manifest is None or ckpt_manifest == expected_manifest_checksum):
                print(f"[Resume Discovery] Found valid prior checkpoint: {cand} (step {step})")
                return cand, ckpt
        except Exception as e:
            print(f"[Resume Discovery] Skipping unreadable checkpoint {cand}: {e}")
    return None


def _run_pilot_1k(out_dir: Path, git_commit: str) -> Dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA device is not available!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Device] Using {device}: {gpu_name}")

    from face_sr.config import load_config
    from face_sr.data.manifest import compute_manifest_checksum
    from face_sr.ema import ModelEMA
    from face_sr.losses import L1Loss
    from face_sr.metrics import calculate_psnr, calculate_ssim
    from face_sr.models.registry import build_model
    from face_sr.optim import build_optimizer, build_scheduler
    from face_sr.seed import seed_everything
    from face_sr.train import (
        apply_ema_initialization,
        build_train_val_datasets,
        load_checkpoint,
        save_checkpoint,
        seed_worker,
        setup_amp,
    )

    # 1. Verify E3 Source Checkpoint
    source_ckpt = Path("/workspace/face_sr/runs/phase_e3_30k/best.pt")
    if not source_ckpt.is_file():
        raise FileNotFoundError(f"Source E3 checkpoint not found at: {source_ckpt}")

    e3_sha = compute_file_sha256(source_ckpt)
    print(f"[Source Checkpoint] Path: {source_ckpt}")
    print(f"[Source Checkpoint] SHA-256: {e3_sha}")
    assert e3_sha == EXPECTED_E3_SHA256, (
        f"Checkpoint SHA-256 mismatch! Expected {EXPECTED_E3_SHA256}, got {e3_sha}"
    )

    # 2. Configuration Setup
    cfg = load_config("configs/face_swinir_sparnethd_finetune.yaml")
    target_steps = 1000
    cfg["train"]["steps"] = target_steps
    cfg["train"]["val_interval"] = target_steps
    cfg["train"]["checkpoint_interval"] = 250  # Checkpoint every 250 steps for resume safety
    cfg["train"]["log_interval"] = 50
    cfg["train"]["batch_size"] = 16
    # Scheduler: total_steps=5000 preserving cosine decay profile
    cfg["train"]["scheduler"]["total_steps"] = 5000

    # Save actual run config to out_dir
    run_cfg_path = out_dir / "actual_run_config.yaml"
    with open(run_cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False)

    seed = cfg.get("seed", 42)
    seed_everything(seed)

    # 3. Datasets and Manifest Checksum
    train_dataset, val_dataset, manifest_checksum = build_train_val_datasets(cfg)
    assert manifest_checksum == EXPECTED_MANIFEST_SHA256, (
        f"Manifest SHA-256 mismatch! Expected {EXPECTED_MANIFEST_SHA256}, got {manifest_checksum}"
    )
    print(f"[Dataset] Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    print(f"[Dataset] Manifest SHA-256: {manifest_checksum}")

    # Build model, optimizer, scheduler, EMA, AMP
    model = build_model(cfg["model"]).to(device)
    optimizer = build_optimizer(model, cfg["train"])
    scheduler = build_scheduler(optimizer, cfg["train"])
    ema = ModelEMA(model, decay=0.999, device=device)
    amp_enabled, amp_dtype, scaler = setup_amp(cfg["train"].get("amp", "bf16_auto"), device)
    criterion = L1Loss()

    # 4. Check for in-progress resume or perform fresh --init-ema initialization
    resume_candidate = _scan_for_resume_checkpoint(out_dir, manifest_checksum)
    if resume_candidate is not None:
        resume_path, resume_dict = resume_candidate
        start_step = int(resume_dict["step"])
        print(f"[Resume Execution] Resuming interrupted run from {resume_path} at step {start_step}...")
        load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            ema=ema,
            scaler=scaler,
        )
        init_mode = f"resumed_from_{resume_path.name}"
    else:
        print(f"[Fresh Initialization] Initializing model strictly from E3 EMA weights (step 0)...")
        init_meta = apply_ema_initialization(model, cfg, source_ckpt)
        assert init_meta["source_step"] == 30000, f"Expected step 30000, got {init_meta['source_step']}"
        # Update fresh EMA to mirror initialized weights
        ema.ema_model.load_state_dict(model.state_dict(), strict=True)
        start_step = 0
        init_mode = "init_ema_from_e3_best"

    curr_lr = scheduler.get_lr_at_step(start_step) if scheduler is not None else optimizer.param_groups[0]["lr"]
    print(f"--> Initialized in mode '{init_mode}' at step {start_step} (LR: {curr_lr:.8f})")

    if start_step >= target_steps:
        print(f"[Done] Checkpoint at step {start_step} has already reached target {target_steps} steps!")
        return {"status": "ALREADY_COMPLETED", "step": start_step}

    g = torch.Generator()
    g.manual_seed(seed + start_step)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"].get("num_workers", 8),
        pin_memory=cfg["train"].get("pin_memory", True),
        persistent_workers=cfg["train"].get("persistent_workers", True),
        generator=g,
        worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"].get("num_workers", 8),
        pin_memory=cfg["train"].get("pin_memory", True),
        persistent_workers=cfg["train"].get("persistent_workers", True),
    )

    # 5. Training Loop
    print(f"\n[Training] Starting fine-tuning from step {start_step + 1} to {target_steps}...")
    torch.cuda.reset_peak_memory_stats(device)
    train_start_time = time.time()
    warmup_duration: Optional[float] = None
    post_warmup_start: Optional[float] = None

    model.train()
    step = start_step
    losses: list[float] = []
    data_iter = iter(train_loader)

    while step < target_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        step += 1
        lr_imgs = batch["lr"].to(device, non_blocking=True)
        hr_imgs = batch["hr"].to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            sr_imgs = model(lr_imgs)
            loss = criterion(sr_imgs, hr_imgs)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        loss_val = float(loss.item())
        losses.append(loss_val)

        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.update(model)

        # Track warmup timing
        if step == start_step + 10:
            torch.cuda.synchronize()
            warmup_duration = time.time() - train_start_time
            post_warmup_start = time.time()
            print(f"  [Warmup Complete] Steps {start_step + 1}-{step} elapsed: {warmup_duration:.2f}s ({(10 / warmup_duration):.2f} steps/s)")

        # Logging
        if step % cfg["train"].get("log_interval", 50) == 0 or step == target_steps:
            torch.cuda.synchronize()
            current_lr = scheduler.get_lr_at_step(step) if scheduler is not None else optimizer.param_groups[0]["lr"]
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            print(f"  Step [{step:4d}/{target_steps}] - Loss: {loss_val:.5f} - LR: {current_lr:.8f} - Peak VRAM: {peak_mb:.1f} MB")

        # Periodic Checkpointing for resume safety
        if step % cfg["train"].get("checkpoint_interval", 250) == 0 and step < target_steps:
            torch.cuda.synchronize()
            periodic_path = out_dir / f"checkpoint_step_{step}.pt"
            last_path = out_dir / "last.pt"
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=step,
                config=cfg,
                save_path=periodic_path,
                manifest_checksum=manifest_checksum,
                scaler=scaler,
                train_time_seconds=time.time() - train_start_time,
                ema=ema,
                scheduler=scheduler,
            )
            shutil.copy2(periodic_path, last_path)
            runs_volume.commit()
            print(f"  [Checkpoint Saved] Step {step} saved to {periodic_path.name} and committed to volume.")

    torch.cuda.synchronize()
    train_end_time = time.time()
    total_train_duration = train_end_time - train_start_time

    if post_warmup_start is not None:
        post_warmup_duration = train_end_time - post_warmup_start
        post_warmup_steps = target_steps - (start_step + 10)
        post_warmup_steps_per_sec = post_warmup_steps / max(1e-6, post_warmup_duration)
    else:
        post_warmup_steps_per_sec = (target_steps - start_step) / max(1e-6, total_train_duration)

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    # 6. Step 1000 Validation Pass on Full Val Split (2,993 images)
    print(f"\n[Validation] Running full validation pass at step {target_steps} ({len(val_dataset)} images)...")
    val_start_time = time.time()
    model.eval()
    ema.ema_model.eval()

    raw_psnrs: list[float] = []
    raw_ssims: list[float] = []
    ema_psnrs: list[float] = []
    ema_ssims: list[float] = []

    with torch.no_grad():
        for v_batch in val_loader:
            v_lr = v_batch["lr"].to(device, non_blocking=True)
            v_hr = v_batch["hr"].to(device, non_blocking=True)

            # Raw model
            v_sr_raw = model(v_lr).clamp(0.0, 1.0)
            _, p_raw = calculate_psnr(v_sr_raw, v_hr, crop_border=4)
            _, s_raw = calculate_ssim(v_sr_raw, v_hr, crop_border=4)
            raw_psnrs.extend(p_raw)
            raw_ssims.extend(s_raw)

            # EMA model
            v_sr_ema = ema.ema_model(v_lr).clamp(0.0, 1.0)
            _, p_ema = calculate_psnr(v_sr_ema, v_hr, crop_border=4)
            _, s_ema = calculate_ssim(v_sr_ema, v_hr, crop_border=4)
            ema_psnrs.extend(p_ema)
            ema_ssims.extend(s_ema)

    torch.cuda.synchronize()
    val_end_time = time.time()
    val_duration = val_end_time - val_start_time

    val_raw_psnr = float(sum(raw_psnrs) / len(raw_psnrs))
    val_raw_ssim = float(sum(raw_ssims) / len(raw_ssims))
    val_ema_psnr = float(sum(ema_psnrs) / len(ema_psnrs))
    val_ema_ssim = float(sum(ema_ssims) / len(ema_ssims))

    print(f"  [Validation Complete] Elapsed: {val_duration:.2f}s ({len(raw_psnrs)} validation images)")
    print(f"  Raw: PSNR={val_raw_psnr:.4f} dB, SSIM={val_raw_ssim:.4f}")
    print(f"  EMA: PSNR={val_ema_psnr:.4f} dB, SSIM={val_ema_ssim:.4f}")

    # 7. Save Step 1000, last.pt, and best.pt
    print("\n[Checkpointing] Saving step 1000, last.pt, and best.pt...")
    step_ckpt_path = out_dir / "checkpoint_step_1000.pt"
    last_ckpt_path = out_dir / "last.pt"
    best_ckpt_path = out_dir / "best.pt"

    ckpt_metadata = {
        "val_psnr": val_ema_psnr,
        "val_ssim": val_ema_ssim,
        "raw_val_psnr": val_raw_psnr,
        "raw_val_ssim": val_raw_ssim,
        "best_val_psnr": val_ema_psnr,
        "best_val_step": target_steps,
        "manifest_checksum": manifest_checksum,
        "git_commit": git_commit or os.environ.get("FACE_SR_GIT_COMMIT", ""),
        "source_checkpoint": str(source_ckpt),
        "source_checkpoint_sha256": e3_sha,
        "initialization_mode": init_mode,
        "evaluated_weights": "ema",
    }

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=target_steps,
        config=cfg,
        save_path=step_ckpt_path,
        val_psnr=val_ema_psnr,
        val_step=target_steps,
        manifest_checksum=manifest_checksum,
        scaler=scaler,
        train_time_seconds=total_train_duration,
        ema=ema,
        scheduler=scheduler,
    )

    # Augment saved checkpoint with provenance fields
    saved_dict = torch.load(step_ckpt_path, map_location="cpu", weights_only=False)
    saved_dict.update(ckpt_metadata)
    torch.save(saved_dict, step_ckpt_path)
    shutil.copy2(step_ckpt_path, last_ckpt_path)
    shutil.copy2(step_ckpt_path, best_ckpt_path)

    # Strict reload test
    test_model = build_model(cfg["model"]).to(device)
    saved_dict = torch.load(step_ckpt_path, map_location="cpu", weights_only=False)
    test_model.load_state_dict(saved_dict["model_state_dict"], strict=True)
    test_model.load_state_dict(saved_dict["ema_state_dict"], strict=True)
    assert saved_dict["step"] == target_steps
    assert saved_dict["manifest_checksum"] == manifest_checksum
    print("  [Verification] Checkpoint step 1000 reloaded strictly (model and EMA).")

    # Read baseline metrics dynamically from source E3 checkpoint metadata
    e3_ckpt_dict = torch.load(source_ckpt, map_location="cpu", weights_only=False)
    e3_full_val_psnr = float(e3_ckpt_dict.get("val_psnr") or e3_ckpt_dict.get("best_val_psnr"))
    e3_full_val_ssim = float(e3_ckpt_dict.get("val_ssim")) if e3_ckpt_dict.get("val_ssim") is not None else None

    # 8. Compute Estimates and Summary Report
    a10_hourly_rate = 1.10
    a10_rate_per_sec = a10_hourly_rate / 3600.0
    total_wallclock_seconds = total_train_duration + val_duration
    actual_job_cost_usd = total_wallclock_seconds * a10_rate_per_sec

    report: Dict[str, Any] = {
        "status": "COMPLETED",
        "pilot_metadata": {
            "title": "SPARNetHD-Style 1,000-Step Fine-Tuning Pilot on NVIDIA A10G",
            "git_commit": git_commit or os.environ.get("FACE_SR_GIT_COMMIT", ""),
            "manifest_checksum": manifest_checksum,
            "source_checkpoint": str(source_ckpt),
            "source_checkpoint_sha256": e3_sha,
            "actual_run_config": str(run_cfg_path),
            "device": f"{device}: {gpu_name}",
            "gpu_type": "A10G",
            "peak_vram_mb": round(peak_vram_mb, 2),
            "batch_size": cfg["train"]["batch_size"],
            "amp_dtype": str(amp_dtype),
        },
        "training_summary": {
            "start_step": start_step,
            "final_step": target_steps,
            "total_train_steps": target_steps - start_step,
            "post_warmup_throughput_steps_per_sec": round(post_warmup_steps_per_sec, 3),
            "total_train_wallclock_seconds": round(total_train_duration, 2),
            "validation_wallclock_seconds": round(val_duration, 2),
            "total_job_wallclock_seconds": round(total_wallclock_seconds, 2),
            "total_job_duration_minutes": round(total_wallclock_seconds / 60.0, 2),
            "actual_job_cost_usd": round(actual_job_cost_usd, 4),
        },
        "step_1000_full_val_metrics": {
            "num_val_images": len(val_dataset),
            "protocol": "Track A Bicubic RGB crop_border=4",
            "raw_psnr": round(val_raw_psnr, 4),
            "raw_ssim": round(val_raw_ssim, 4),
            "ema_psnr": round(val_ema_psnr, 4),
            "ema_ssim": round(val_ema_ssim, 4),
            "e3_full_val_ema_psnr": round(e3_full_val_psnr, 6),
            "delta_psnr_vs_e3_full_val": round(val_ema_psnr - e3_full_val_psnr, 4),
        },
        "loss_summary": {
            "initial_loss_step_1": round(losses[0], 5),
            "final_loss_step_1000": round(losses[-1], 5),
            "min_loss": round(min(losses), 5),
            "max_loss": round(max(losses), 5),
            "all_losses_finite": all(torch.isfinite(torch.tensor(losses)).tolist()),
        },
        "checkpoint_artifacts": {
            "step_1000_checkpoint": str(step_ckpt_path),
            "step_1000_sha256": compute_file_sha256(step_ckpt_path),
            "last_checkpoint": str(last_ckpt_path),
            "last_sha256": compute_file_sha256(last_ckpt_path),
            "best_checkpoint": str(best_ckpt_path),
            "best_sha256": compute_file_sha256(best_ckpt_path),
        },
    }

    report_path = out_dir / "pilot_1k_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n[Volume Sync] Committing updated runs volume to Modal...")
    runs_volume.commit()

    print("\n==================================================================")
    print("      SPARNetHD-Style 1,000-Step Pilot Completed Successfully!     ")
    print("==================================================================")
    print(f" Peak VRAM:       {report['pilot_metadata']['peak_vram_mb']} MB")
    print(f" Throughput:      {report['training_summary']['post_warmup_throughput_steps_per_sec']} steps/s")
    print(f" Train Duration:  {report['training_summary']['total_train_wallclock_seconds']} s")
    print(f" Val Duration:    {report['training_summary']['validation_wallclock_seconds']} s")
    print(f" Total Duration:  {report['training_summary']['total_job_duration_minutes']} min")
    print(f" Actual Cost:     ${report['training_summary']['actual_job_cost_usd']}")
    print(f" Full Val EMA:    PSNR={report['step_1000_full_val_metrics']['ema_psnr']} dB, SSIM={report['step_1000_full_val_metrics']['ema_ssim']}")
    print(f" Report Saved To: {report_path}")
    print("==================================================================")

    return report
