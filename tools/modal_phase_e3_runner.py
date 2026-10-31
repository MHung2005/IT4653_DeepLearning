"""Modal Phase E3 Runner: Resilient, Idempotent 5k -> 30k Training on A100-80GB.

Key architectural features:
  - Exact pinned dependencies matching checkpoint environment:
    PyTorch 2.15.0, torchvision 0.29.2, Pillow 13.0.0.
  - Deployed Modal Function with automatic retries (max_retries=3).
  - Idempotent resume: resumes from existing phase_e3_30k/last.pt if present,
    otherwise starts cleanly from phase_e2b/pilot_5k_b32/last.pt (step 5,000).
  - Never deletes existing progress or restarts from scratch on re-invocation.
  - Scheduler total_steps remains 200,000 for cosine continuity.
  - Validates at 10k, 15k, 20k, 25k, 30k (both Raw and EMA metrics).
  - Checkpoint cadence: every 2,500 steps, committed to Volume.
  - Supports non-blocking `spawn()` returning Call ID for true background execution.
  - Strictly prevents access to split='test'.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, Optional

import modal
import torch
from torch.utils.data import DataLoader

# Modern Modal App for Phase E3
app = modal.App("face-sr-phase-e3")

# Persistent Volumes
data_volume = modal.Volume.from_name("face-sr-data-v2", create_if_missing=True)
runs_volume = modal.Volume.from_name("face-sr-runs-v2", create_if_missing=True)

VOLUME_MOUNTS = {
    "/workspace/face_sr/data": data_volume,
    "/workspace/face_sr/runs": runs_volume,
}

# Image pinned strictly to checkpoint environment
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


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8.0,
    volumes=VOLUME_MOUNTS,
    timeout=28800,  # 8 hours max execution
    retries=modal.Retries(max_retries=3, backoff_coefficient=2.0),
)
def train_30k_fn(git_commit: str = "") -> Dict[str, Any]:
    """Execute Phase E3 training: resume from step 5,000 to total_steps=30,000."""
    if git_commit:
        os.environ["FACE_SR_GIT_COMMIT"] = git_commit

    out_dir = Path("/workspace/face_sr/runs/phase_e3_30k")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("==================================================================")
    print("      Modal Phase E3: FaceSwinIR 5k -> 30k Resilient Training      ")
    print("==================================================================")
    assert torch.cuda.is_available(), "CUDA device is not available!"
    device = torch.device("cuda")

    from face_sr.config import load_config, validate_config
    from face_sr.data.dataset import FaceSRDataset
    from face_sr.data.manifest import compute_manifest_checksum
    from face_sr.ema import ModelEMA
    from face_sr.losses import L1Loss
    from face_sr.models.registry import build_model
    from face_sr.optim import build_optimizer, build_scheduler
    from face_sr.seed import seed_everything
    from face_sr.train import load_checkpoint, seed_worker, setup_amp, train_steps

    # 1. Determine resume checkpoint (idempotent check)
    e3_last_ckpt = out_dir / "last.pt"
    e2b_pilot_ckpt = Path("/workspace/face_sr/runs/phase_e2b/pilot_5k_b32/last.pt")

    if e3_last_ckpt.is_file():
        resume_ckpt_path = e3_last_ckpt
        print(f"[Idempotent Resume] Resuming from existing Phase E3 checkpoint: {resume_ckpt_path}")
    elif e2b_pilot_ckpt.is_file():
        resume_ckpt_path = e2b_pilot_ckpt
        print(f"[Initial Resume] Resuming from Phase E2b Pilot checkpoint: {resume_ckpt_path}")
    else:
        raise FileNotFoundError(
            f"Neither E3 checkpoint ({e3_last_ckpt}) nor E2b checkpoint ({e2b_pilot_ckpt}) was found!"
        )

    # 2. Load Configuration and Setup Architecture
    cfg = load_config("configs/face_swinir.yaml")
    cfg["train"]["steps"] = 30000
    cfg["train"]["batch_size"] = 32
    cfg["train"]["val_interval"] = 5000
    cfg["train"]["checkpoint_interval"] = 2500
    cfg["train"]["log_interval"] = 100
    # Keep cosine scheduler trajectory over 200,000 steps
    cfg["train"]["scheduler"]["total_steps"] = 200000
    cfg["train"]["scheduler"]["warmup_steps"] = 2000
    cfg["train"]["scheduler"]["min_lr"] = 0.000001
    validate_config(cfg)

    seed = cfg.get("seed", 42)
    seed_everything(seed)

    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg["train"])
    scheduler = build_scheduler(optimizer, cfg["train"])
    ema_cfg = cfg["train"].get("ema", {})
    ema = ModelEMA(model, decay=float(ema_cfg.get("decay", 0.999)), device=device) if ema_cfg.get("enabled", False) else None
    criterion = L1Loss()
    amp_enabled, amp_dtype, scaler = setup_amp(cfg["train"].get("amp", "bf16_auto"), device)

    # 3. Load Checkpoint State
    print(f"Loading checkpoint states from: {resume_ckpt_path}")
    ckpt_meta = load_checkpoint(
        resume_ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        ema=ema,
        scaler=scaler,
    )
    start_step = ckpt_meta.get("step", 0)
    best_val_psnr = ckpt_meta.get("best_val_psnr", 0.0)
    current_lr = scheduler.get_lr_at_step(start_step)

    print(f"--> Resumed successfully at step {start_step} (Best Val PSNR: {best_val_psnr:.4f} dB, LR: {current_lr:.8f})")
    if start_step >= 30000:
        print(f"[Done] Checkpoint at step {start_step} has already reached target 30,000 steps!")
        return {"status": "ALREADY_COMPLETED", "step": start_step, "best_val_psnr": best_val_psnr}

    # 4. Prepare Datasets (Strictly split='train' and split='val')
    manifest_path = Path(cfg["data"]["manifests_root"]) / "manifest.csv"
    manifest_checksum = compute_manifest_checksum(manifest_path)
    train_dataset = FaceSRDataset(
        images_root=cfg["data"]["images_root"],
        manifest_path=manifest_path,
        split="train",
    )
    val_dataset = FaceSRDataset(
        images_root=cfg["data"]["images_root"],
        manifest_path=manifest_path,
        split="val",
    )
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)} (Checksum: {manifest_checksum})")

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        generator=loader_generator,
        worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    # 5. Volume Commit Callbacks
    def on_val_end(step: int, val_log: Dict[str, Any]):
        print(f"[Volume Commit] Validation completed at step {step}. Committing runs volume...")
        runs_volume.commit()

    def on_ckpt_saved(step: int, ckpt_path: str):
        print(f"[Volume Commit] Checkpoint saved at step {step} ({ckpt_path}). Committing runs volume...")
        runs_volume.commit()

    # 6. Execute Training Loop to 30,000 steps
    t0 = time.time()
    train_res = train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=30000,
        device=device,
        val_loader=val_loader,
        val_interval=5000,
        checkpoint_interval=2500,
        checkpoint_dir=out_dir,
        config=cfg,
        start_step=start_step,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        scaler=scaler,
        manifest_checksum=manifest_checksum,
        ema=ema,
        scheduler=scheduler,
        log_interval=100,
        post_validation_callback=on_val_end,
        post_checkpoint_callback=on_ckpt_saved,
    )
    elapsed_time = time.time() - t0

    # 7. Final Report & Strict Reload Verification
    best_ckpt_path = out_dir / "best.pt"
    assert best_ckpt_path.is_file(), f"Expected best.pt at {best_ckpt_path}"

    test_model = build_model(cfg).to(device)
    load_checkpoint(best_ckpt_path, model=test_model)
    test_model.eval()
    with torch.no_grad():
        test_out = test_model(torch.zeros(1, 3, 64, 64, device=device))
    assert test_out.shape == (1, 3, 256, 256), f"Unexpected test shape: {test_out.shape}"
    print("[OK] Strict reload verification passed for Phase E3 best.pt")

    report = {
        "status": "PASS",
        "phase": "E3",
        "resumed_from": str(resume_ckpt_path),
        "start_step": start_step,
        "final_step": 30000,
        "best_val_psnr": train_res.get("best_val_psnr"),
        "total_train_seconds": round(elapsed_time, 2),
        "manifest_checksum": manifest_checksum,
        "test_split_accessed": False,
    }

    report_path = out_dir / "phase_e3_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    runs_volume.commit()
    print(f"[OK] Phase E3 Complete! Saved report: {report_path}")
    return report


@app.local_entrypoint()
def main(mode: str = "help", git_commit: str = ""):
    """CLI orchestrator for Phase E3 deployment and execution."""
    if not git_commit:
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            ).decode().strip()
        except Exception:
            git_commit = "unknown"

    if mode == "spawn":
        print(f"Spawning background detached call for Phase E3 (Git Commit: {git_commit})...")
        call = train_30k_fn.spawn(git_commit=git_commit)
        print(f"\n[SPAWNED SUCCESSFULLY]")
        print(f"  Call ID: {call.object_id}")
        print(f"  To stream logs: modal call logs {call.object_id}")
        print(f"  Live Dashboard: https://modal.com/apps/nghunganh110/main")
    elif mode == "run":
        print(f"Executing Phase E3 in attached client mode (Git Commit: {git_commit})...")
        res = train_30k_fn.remote(git_commit=git_commit)
        print(f"Execution finished: {res}")
    else:
        print("Usage:")
        print("  modal run tools/modal_phase_e3_runner.py --mode spawn   # Spawns cloud background execution (safe to close laptop)")
        print("  modal run tools/modal_phase_e3_runner.py --mode run     # Runs attached and streams live output")
