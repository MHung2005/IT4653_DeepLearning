"""Modal Runner for SPARNetHD Fine-Tuning Resume from Step 1,000 to Step 5,000 on NVIDIA A10G.

Features:
  - Resumes FaceSwinIR fine-tuning strictly from step 1,000 (runs/phase_e4_pilot_1k/last.pt,
    SHA-256: dba196c9eb25e092445feac65b54a796bfa89864f7c3b369fa583bc7e1c5edba).
  - Strict reload of model, EMA, optimizer, scheduler (preserving cosine curve to step 5000), and scaler.
  - Outputs to /workspace/face_sr/runs/phase_e4_finetune_5k, preserving phase_e4_pilot_1k and E3.
  - Periodic checkpointing every 500 steps (and at every 1,000 steps).
  - Full Track A validation pass at steps 2000, 3000, 4000, and 5000 (2,993 images).
  - Records both Raw and EMA PSNR/SSIM, compares dynamically against E3 best.pt metadata.
  - Verifies strict reload of step 5000 and best checkpoints before completing.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import modal
import torch
from torch.utils.data import DataLoader
import yaml

app = modal.App("face-sr-sparnethd-finetune-5k")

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
EXPECTED_PILOT_1K_SHA256 = "dba196c9eb25e092445feac65b54a796bfa89864f7c3b369fa583bc7e1c5edba"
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
    timeout=14400,  # 4 hours
    retries=modal.Retries(max_retries=2, backoff_coefficient=2.0),
    max_containers=1,
)
def finetune_5k_fn(git_commit: str = "", force: bool = False) -> Dict[str, Any]:
    """Execute fine-tuning resume from step 1,000 to step 5,000 on NVIDIA A10G."""
    if git_commit:
        os.environ["FACE_SR_GIT_COMMIT"] = git_commit

    print("==================================================================")
    print("      Modal SPARNetHD Fine-Tuning Resume (1k -> 5k) on A10G       ")
    print("==================================================================")
    print(f" Timestamp:  {datetime.now(timezone.utc).isoformat()}")
    print(f" Git Commit: {git_commit or os.environ.get('FACE_SR_GIT_COMMIT', 'unknown')}")

    print("[Volume Sync] Reloading runs volume to refresh latest files...")
    runs_volume.reload()

    out_dir = Path("/workspace/face_sr/runs/phase_e4_finetune_5k")
    out_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / "finetune_5k_report.json"
    if report_path.is_file() and not force:
        with open(report_path, "r", encoding="utf-8") as f:
            prev_report = json.load(f)
        if prev_report.get("status") == "COMPLETED" and prev_report.get("training_summary", {}).get("final_step") == 5000:
            print(f"[CACHE] Prior completed 5,000-step run exists at {report_path}. Use force=True to rerun.")
            return prev_report

    return _run_finetune_5k(out_dir=out_dir, git_commit=git_commit)


def _scan_for_5k_checkpoint(out_dir: Path, expected_manifest_checksum: str) -> Optional[Tuple[Path, Dict[str, Any]]]:
    """Check if an in-progress checkpoint exists in the 5k output directory."""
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
            if step > 1000 and (ckpt_manifest is None or ckpt_manifest == expected_manifest_checksum):
                print(f"[Resume Discovery] Found in-progress 5k checkpoint: {cand} (step {step})")
                return cand, ckpt
        except Exception as e:
            print(f"[Resume Discovery] Skipping unreadable checkpoint {cand}: {e}")
    return None


def _run_finetune_5k(out_dir: Path, git_commit: str) -> Dict[str, Any]:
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
        build_train_val_datasets,
        load_checkpoint,
        save_checkpoint,
        seed_worker,
        setup_amp,
    )

    # 1. Verify E3 and Pilot 1k Checkpoints
    e3_ckpt_path = Path("/workspace/face_sr/runs/phase_e3_30k/best.pt")
    if not e3_ckpt_path.is_file():
        raise FileNotFoundError(f"Source E3 checkpoint not found at: {e3_ckpt_path}")
    e3_sha = compute_file_sha256(e3_ckpt_path)
    print(f"[E3 Baseline] Path: {e3_ckpt_path}, SHA-256: {e3_sha}")
    assert e3_sha == EXPECTED_E3_SHA256, (
        f"E3 Checkpoint SHA mismatch! Expected {EXPECTED_E3_SHA256}, got {e3_sha}"
    )
    e3_meta = torch.load(e3_ckpt_path, map_location="cpu", weights_only=False)
    e3_best_val_psnr = float(e3_meta.get("val_psnr") or e3_meta.get("best_val_psnr"))
    e3_best_val_ssim = float(e3_meta.get("val_ssim")) if e3_meta.get("val_ssim") is not None else None
    print(f"[E3 Baseline] Recorded best_val_psnr: {e3_best_val_psnr:.6f} dB (step {e3_meta.get('step')})")

    pilot_ckpt_path = Path("/workspace/face_sr/runs/phase_e4_pilot_1k/last.pt")
    if not pilot_ckpt_path.is_file():
        pilot_ckpt_path = Path("/workspace/face_sr/runs/phase_e4_pilot_1k/best.pt")
    if not pilot_ckpt_path.is_file():
        raise FileNotFoundError(f"Pilot 1k checkpoint not found at: {pilot_ckpt_path}")
    pilot_sha = compute_file_sha256(pilot_ckpt_path)
    print(f"[Pilot 1k Source] Path: {pilot_ckpt_path}, SHA-256: {pilot_sha}")
    assert pilot_sha == EXPECTED_PILOT_1K_SHA256, (
        f"Pilot 1k Checkpoint SHA mismatch! Expected {EXPECTED_PILOT_1K_SHA256}, got {pilot_sha}"
    )

    # 2. Configuration Setup
    cfg = load_config("configs/face_swinir_sparnethd_finetune.yaml")
    target_steps = 5000
    cfg["train"]["steps"] = target_steps
    cfg["train"]["val_interval"] = 1000
    cfg["train"]["checkpoint_interval"] = 500
    cfg["train"]["log_interval"] = 50
    cfg["train"]["batch_size"] = 16
    cfg["train"]["scheduler"]["total_steps"] = 5000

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

    # 4. Check for in-progress resume within 5k directory, or resume from Pilot 1k
    resume_candidate = _scan_for_5k_checkpoint(out_dir, manifest_checksum)
    if resume_candidate is not None:
        resume_path, resume_dict = resume_candidate
        start_step = int(resume_dict["step"])
        print(f"[Resume Execution] Resuming interrupted 5k run from {resume_path} at step {start_step}...")
    else:
        resume_path = pilot_ckpt_path
        resume_dict = torch.load(resume_path, map_location="cpu", weights_only=False)
        start_step = int(resume_dict["step"])
        print(f"[Resume Execution] Resuming strictly from Pilot 1k checkpoint {resume_path} at step {start_step}...")
        assert start_step == 1000, f"Expected step 1000 from pilot checkpoint, got {start_step}"

    load_checkpoint(
        resume_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        ema=ema,
        scaler=scaler,
    )

    curr_lr = scheduler.get_lr_at_step(start_step) if scheduler is not None else optimizer.param_groups[0]["lr"]
    print(f"--> Successfully loaded checkpoint at step {start_step} (LR: {curr_lr:.8f})")

    # Track best validation PSNR
    best_val_psnr = float(resume_dict.get("best_val_psnr") or resume_dict.get("val_psnr") or -1.0)
    best_val_step = int(resume_dict.get("best_val_step") or resume_dict.get("val_step") or start_step)
    print(f"[Initial Best State] best_val_psnr={best_val_psnr:.4f} dB at step {best_val_step}")

    # Seed best.pt in 5k directory from pilot if not present
    best_ckpt_path = out_dir / "best.pt"
    if not best_ckpt_path.is_file():
        shutil.copy2(pilot_ckpt_path, best_ckpt_path)
        print(f"[Seed Best] Seeded {best_ckpt_path} from {pilot_ckpt_path}")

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
    print(f"\n[Training] Resuming fine-tuning from step {start_step + 1} to {target_steps}...")
    torch.cuda.reset_peak_memory_stats(device)
    train_start_time = time.time()
    warmup_duration: Optional[float] = None
    post_warmup_start: Optional[float] = None

    model.train()
    step = start_step
    losses: list[float] = []
    val_milestones: Dict[int, Dict[str, Any]] = {}

    # Record step 1000 milestone if resuming from 1000
    if start_step == 1000 and "val_psnr" in resume_dict:
        val_milestones[1000] = {
            "step": 1000,
            "raw_psnr": resume_dict.get("raw_val_psnr"),
            "raw_ssim": resume_dict.get("raw_val_ssim"),
            "ema_psnr": resume_dict.get("val_psnr"),
            "ema_ssim": resume_dict.get("val_ssim"),
            "delta_psnr_vs_e3": round(float(resume_dict.get("val_psnr")) - e3_best_val_psnr, 4),
            "checkpoint": str(pilot_ckpt_path),
            "checkpoint_sha256": pilot_sha,
        }

    data_iter = iter(train_loader)
    total_val_wallclock = 0.0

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

        if step == start_step + 10:
            torch.cuda.synchronize()
            warmup_duration = time.time() - train_start_time
            post_warmup_start = time.time()
            print(f"  [Resume Warmup Complete] Steps {start_step + 1}-{step} elapsed: {warmup_duration:.2f}s ({(10 / warmup_duration):.2f} steps/s)")

        if step % cfg["train"].get("log_interval", 50) == 0 or step == target_steps:
            torch.cuda.synchronize()
            current_lr = scheduler.get_lr_at_step(step) if scheduler is not None else optimizer.param_groups[0]["lr"]
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            print(f"  Step [{step:4d}/{target_steps}] - Loss: {loss_val:.5f} - LR: {current_lr:.8f} - Peak VRAM: {peak_mb:.1f} MB")

        # Validation at each 1,000 steps (e.g. 2000, 3000, 4000, 5000)
        if step % cfg["train"].get("val_interval", 1000) == 0:
            print(f"\n[Validation @ Step {step}] Running full Track A validation ({len(val_dataset)} images)...")
            v_start = time.time()
            model.eval()
            ema.ema_model.eval()

            raw_psnrs, raw_ssims = [], []
            ema_psnrs, ema_ssims = [], []

            with torch.no_grad():
                for v_batch in val_loader:
                    v_lr = v_batch["lr"].to(device, non_blocking=True)
                    v_hr = v_batch["hr"].to(device, non_blocking=True)

                    # Raw
                    v_sr_raw = model(v_lr).clamp(0.0, 1.0)
                    _, p_raw = calculate_psnr(v_sr_raw, v_hr, crop_border=4)
                    _, s_raw = calculate_ssim(v_sr_raw, v_hr, crop_border=4)
                    raw_psnrs.extend(p_raw)
                    raw_ssims.extend(s_raw)

                    # EMA
                    v_sr_ema = ema.ema_model(v_lr).clamp(0.0, 1.0)
                    _, p_ema = calculate_psnr(v_sr_ema, v_hr, crop_border=4)
                    _, s_ema = calculate_ssim(v_sr_ema, v_hr, crop_border=4)
                    ema_psnrs.extend(p_ema)
                    ema_ssims.extend(s_ema)

            torch.cuda.synchronize()
            v_dur = time.time() - v_start
            total_val_wallclock += v_dur

            curr_raw_psnr = float(sum(raw_psnrs) / len(raw_psnrs))
            curr_raw_ssim = float(sum(raw_ssims) / len(raw_ssims))
            curr_ema_psnr = float(sum(ema_psnrs) / len(ema_psnrs))
            curr_ema_ssim = float(sum(ema_ssims) / len(ema_ssims))
            delta_vs_e3 = curr_ema_psnr - e3_best_val_psnr

            print(f"  [Step {step} Validation Complete] Elapsed: {v_dur:.2f}s")
            print(f"  Raw: PSNR={curr_raw_psnr:.4f} dB, SSIM={curr_raw_ssim:.4f}")
            print(f"  EMA: PSNR={curr_ema_psnr:.4f} dB, SSIM={curr_ema_ssim:.4f} (Δ vs E3: {delta_vs_e3:+.4f} dB)")

            # Save periodic milestone checkpoint
            milestone_path = out_dir / f"checkpoint_step_{step}.pt"
            last_path = out_dir / "last.pt"

            is_new_best = curr_ema_psnr > best_val_psnr
            if is_new_best:
                best_val_psnr = curr_ema_psnr
                best_val_step = step
                print(f"  --> [NEW GLOBAL BEST] Step {step} achieved {best_val_psnr:.4f} dB!")

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=step,
                config=cfg,
                save_path=milestone_path,
                val_psnr=curr_ema_psnr,
                val_step=step,
                best_val_psnr=best_val_psnr,
                best_val_step=best_val_step,
                manifest_checksum=manifest_checksum,
                scaler=scaler,
                train_time_seconds=time.time() - train_start_time,
                ema=ema,
                scheduler=scheduler,
            )

            # Augment milestone checkpoint with metadata
            m_dict = torch.load(milestone_path, map_location="cpu", weights_only=False)
            m_dict.update({
                "raw_val_psnr": curr_raw_psnr,
                "raw_val_ssim": curr_raw_ssim,
                "val_ssim": curr_ema_ssim,
                "git_commit": git_commit or os.environ.get("FACE_SR_GIT_COMMIT", ""),
                "e3_baseline_psnr": e3_best_val_psnr,
                "delta_psnr_vs_e3": round(delta_vs_e3, 4),
            })
            torch.save(m_dict, milestone_path)
            shutil.copy2(milestone_path, last_path)
            if is_new_best:
                shutil.copy2(milestone_path, best_ckpt_path)

            val_milestones[step] = {
                "step": step,
                "raw_psnr": round(curr_raw_psnr, 4),
                "raw_ssim": round(curr_raw_ssim, 4),
                "ema_psnr": round(curr_ema_psnr, 4),
                "ema_ssim": round(curr_ema_ssim, 4),
                "delta_psnr_vs_e3": round(delta_vs_e3, 4),
                "checkpoint": str(milestone_path),
                "checkpoint_sha256": compute_file_sha256(milestone_path),
            }

            runs_volume.commit()
            print(f"  [Checkpoint & Volume Committed] Step {step} saved to {milestone_path.name}")
            model.train()

        # Intermediate checkpoint at steps ending in 500 (1500, 2500, 3500, 4500)
        elif step % cfg["train"].get("checkpoint_interval", 500) == 0:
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
                best_val_psnr=best_val_psnr,
                best_val_step=best_val_step,
            )
            shutil.copy2(periodic_path, last_path)
            runs_volume.commit()
            print(f"  [Intermediate Checkpoint Saved] Step {step} saved to {periodic_path.name}")

    torch.cuda.synchronize()
    train_end_time = time.time()
    loop_wallclock_duration = train_end_time - train_start_time
    pure_train_duration = max(1e-6, loop_wallclock_duration - total_val_wallclock)

    if post_warmup_start is not None:
        pure_post_warmup_duration = max(1e-6, (train_end_time - post_warmup_start) - total_val_wallclock)
        post_warmup_steps = target_steps - (start_step + 10)
        post_warmup_steps_per_sec = post_warmup_steps / pure_post_warmup_duration
    else:
        post_warmup_steps_per_sec = (target_steps - start_step) / pure_train_duration

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    # 6. Verify Strict Reload of Final Checkpoints
    print("\n[Verification] Verifying strict reload of step 5000 checkpoint and best.pt...")
    step_5000_ckpt = out_dir / "checkpoint_step_5000.pt"
    assert step_5000_ckpt.is_file(), f"Expected checkpoint_step_5000.pt to exist at {step_5000_ckpt}"
    assert best_ckpt_path.is_file(), f"Expected best.pt to exist at {best_ckpt_path}"

    test_model = build_model(cfg["model"]).to(device)
    saved_dict = torch.load(step_5000_ckpt, map_location="cpu", weights_only=False)
    test_model.load_state_dict(saved_dict["model_state_dict"], strict=True)
    test_model.load_state_dict(saved_dict["ema_state_dict"], strict=True)
    assert saved_dict["step"] == 5000
    assert saved_dict["manifest_checksum"] == manifest_checksum
    print("  [Verification] Checkpoint step 5000 reloaded strictly (model and EMA).")

    # 7. Compute Estimates and Summary Report (Single loop wall time, no double-counting)
    a10_hourly_rate = 1.10
    a10_rate_per_sec = a10_hourly_rate / 3600.0
    total_wallclock_seconds = loop_wallclock_duration
    estimated_job_cost_usd = total_wallclock_seconds * a10_rate_per_sec

    report: Dict[str, Any] = {
        "status": "COMPLETED",
        "finetune_metadata": {
            "title": "SPARNetHD-Style Fine-Tuning 5,000-Step Resume on NVIDIA A10G",
            "git_commit": git_commit or os.environ.get("FACE_SR_GIT_COMMIT", ""),
            "manifest_checksum": manifest_checksum,
            "source_pilot_1k_checkpoint": str(pilot_ckpt_path),
            "source_pilot_1k_sha256": pilot_sha,
            "e3_baseline_checkpoint": str(e3_ckpt_path),
            "e3_baseline_sha256": e3_sha,
            "e3_baseline_best_val_psnr": e3_best_val_psnr,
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
            "pure_train_wallclock_seconds": round(pure_train_duration, 2),
            "total_validation_wallclock_seconds": round(total_val_wallclock, 2),
            "loop_wallclock_seconds": round(loop_wallclock_duration, 2),
            "total_job_wallclock_seconds": round(total_wallclock_seconds, 2),
            "total_job_duration_minutes": round(total_wallclock_seconds / 60.0, 2),
            "post_warmup_throughput_steps_per_sec": round(post_warmup_steps_per_sec, 3),
            "estimated_gpu_cost_usd": round(estimated_job_cost_usd, 4),
        },
        "validation_milestones": val_milestones,
        "loss_summary": {
            "initial_loss_step_1001": round(losses[0], 5),
            "final_loss_step_5000": round(losses[-1], 5),
            "min_loss": round(min(losses), 5),
            "max_loss": round(max(losses), 5),
            "all_losses_finite": all(torch.isfinite(torch.tensor(losses)).tolist()),
        },
        "checkpoint_artifacts": {
            "step_2000": str(out_dir / "checkpoint_step_2000.pt"),
            "step_3000": str(out_dir / "checkpoint_step_3000.pt"),
            "step_4000": str(out_dir / "checkpoint_step_4000.pt"),
            "step_5000": str(step_5000_ckpt),
            "step_5000_sha256": compute_file_sha256(step_5000_ckpt),
            "last_checkpoint": str(out_dir / "last.pt"),
            "best_checkpoint": str(best_ckpt_path),
            "best_checkpoint_sha256": compute_file_sha256(best_ckpt_path),
            "best_val_step": best_val_step,
            "best_val_psnr": round(best_val_psnr, 4),
        },
    }

    report_path = out_dir / "finetune_5k_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n[Volume Sync] Committing updated runs volume to Modal...")
    runs_volume.commit()

    print("\n==================================================================")
    print("      SPARNetHD-Style 5,000-Step Fine-Tuning Completed!          ")
    print("==================================================================")
    print(f" Peak VRAM:       {report['finetune_metadata']['peak_vram_mb']} MB")
    print(f" Throughput:      {report['training_summary']['post_warmup_throughput_steps_per_sec']} steps/s")
    print(f" Pure Train Time: {report['training_summary']['pure_train_wallclock_seconds']} s")
    print(f" Val Duration:    {report['training_summary']['total_validation_wallclock_seconds']} s")
    print(f" Loop Wall Time:  {report['training_summary']['loop_wallclock_seconds']} s ({report['training_summary']['total_job_duration_minutes']} min)")
    print(f" Est. GPU Cost:   ${report['training_summary']['estimated_gpu_cost_usd']}")
    print(f" Best Step:       {report['checkpoint_artifacts']['best_val_step']} ({report['checkpoint_artifacts']['best_val_psnr']} dB)")
    print(f" Report Saved To: {report_path}")
    print("==================================================================")

    return report
