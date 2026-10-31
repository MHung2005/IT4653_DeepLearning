"""Modal Phase E3 Runner: Resilient, Idempotent 5k -> 30k Training on A100-80GB.

Key architectural features:
  - Exact pinned dependencies matching checkpoint environment:
    PyTorch 2.15.0, torchvision 0.29.2, Pillow 13.0.0.
  - Deployed Modal Function with automatic retries (max_retries=3).
  - Concurrency model:
    max_containers=1 enforces strict sequential execution by the Modal scheduler.
    Any duplicate/concurrent calls are queued sequentially rather than running in parallel.
    Modal Volumes do not provide distributed file locks (concurrent writes use last-write-wins);
    runs_volume.reload() is called before inspecting or writing any files.
  - Runtime estimate:
    Observed end-to-end throughput in Phase E2b: 1.446 steps/s (including validation overhead).
    Estimated remaining duration for 25k steps (5k -> 30k): ~4–5 hours.
    Timeout: 86,400s (24 hours), providing an abundant ~5x safety margin.
  - Comprehensive checkpoint discovery:
    Scans phase_e3_30k (last.pt, periodic checkpoints sorted descending by step)
    and falls back to phase_e2b/pilot_5k_b32. Validates keys, types, steps,
    and manifest checksum; skips and warns on corrupted files.
  - Preserves global best:
    Seeds phase_e3_30k/best.pt from pilot best.pt if not present.
    Passes initial_best_val_psnr and initial_best_val_step to train_steps.
    Never uses best.pt as resume checkpoint.
  - Scheduler total_steps remains 200,000 for cosine continuity.
  - Validates at 10k, 15k, 20k, 25k, 30k (both Raw and EMA metrics).
  - Checkpoint cadence: every 2,500 steps, committed to Volume.
  - Strict final verification: checks raw, EMA, optimizer, and scheduler states.
  - Strictly prevents access to split='test'.
"""

import json
import os
from pathlib import Path
import shutil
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
    timeout=86400,  # 24 hours max execution (full headroom for retries/syncs)
    retries=modal.Retries(max_retries=3, backoff_coefficient=2.0),
    max_containers=1,  # Strictly serialize execution: duplicate calls queue sequentially
)
def train_30k_fn(git_commit: str = "", force: bool = False) -> Dict[str, Any]:
    """Execute Phase E3 training: resume from step 5,000 to total_steps=30,000."""
    if git_commit:
        os.environ["FACE_SR_GIT_COMMIT"] = git_commit

    # Concurrency and Volume consistency:
    # Modal Volumes do not provide distributed file locks (concurrent writes use last-write-wins).
    # Sequential execution is guaranteed by max_containers=1 in the function configuration.
    # We reload runs_volume immediately before inspecting or writing any files.
    print("[Volume Sync] Reloading runs volume to refresh latest files...")
    runs_volume.reload()

    out_dir = Path("/workspace/face_sr/runs/phase_e3_30k")
    out_dir.mkdir(parents=True, exist_ok=True)

    return _run_training_e3(out_dir=out_dir, git_commit=git_commit)


def _run_training_e3(out_dir: Path, git_commit: str) -> Dict[str, Any]:
    print("==================================================================")
    print("      Modal Phase E3: FaceSwinIR 5k -> 30k Resilient Training      ")
    print("==================================================================")
    print(" Throughput baseline: 1.446 steps/s (Phase E2b observed with validation)")
    print(" Estimated duration:  ~4–5 hours for 25k steps (5,000 -> 30,000)")
    print(" Timeout headroom:    86,400s (24 hours)")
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
    from face_sr.train import (
        find_latest_valid_checkpoint,
        load_checkpoint,
        seed_worker,
        setup_amp,
        train_steps,
    )

    # 1. Load Configuration and Setup Architecture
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

    manifest_path = Path(cfg["data"]["manifests_root"]) / "manifest.csv"
    manifest_checksum = compute_manifest_checksum(manifest_path)

    # 3. Find latest valid checkpoint across Phase E3 and Phase E2b pilot
    pilot_dir = Path("/workspace/face_sr/runs/phase_e2b/pilot_5k_b32")
    search_dirs = [out_dir, pilot_dir]
    print(f"[Checkpoint Discovery] Scanning search directories: {search_dirs}")

    resume_ckpt_path, ckpt_meta = find_latest_valid_checkpoint(
        search_dirs=search_dirs,
        expected_manifest_checksum=manifest_checksum,
    )
    start_step = int(ckpt_meta.get("step", 0))
    print(f"[Resume Selection] Resuming from: {resume_ckpt_path} (step {start_step})")

    # 4. Seed and preserve global best checkpoint
    e3_best_ckpt = out_dir / "best.pt"
    pilot_best_ckpt = pilot_dir / "best.pt"

    if not e3_best_ckpt.is_file():
        if pilot_best_ckpt.is_file():
            shutil.copy2(pilot_best_ckpt, e3_best_ckpt)
            print(f"[Seed Global Best] Seeded {e3_best_ckpt} from {pilot_best_ckpt}")
        else:
            print(f"[WARN] Pilot best checkpoint not found at {pilot_best_ckpt}")
    else:
        print(f"[Preserve Global Best] Existing best checkpoint found at {e3_best_ckpt}")

    # Determine global best validation PSNR and step to pass to train_steps
    initial_best_val_psnr = ckpt_meta.get("best_val_psnr")
    initial_best_val_step = ckpt_meta.get("best_val_step")

    if e3_best_ckpt.is_file():
        try:
            best_dict = torch.load(e3_best_ckpt, map_location="cpu", weights_only=False)
            b_psnr = best_dict.get("val_psnr") or best_dict.get("best_val_psnr")
            b_step = best_dict.get("val_step") or best_dict.get("best_val_step")
            if b_psnr is not None:
                if initial_best_val_psnr is None or b_psnr > initial_best_val_psnr:
                    initial_best_val_psnr = float(b_psnr)
                    initial_best_val_step = int(b_step) if b_step is not None else None
        except Exception as e:
            print(f"[WARN] Could not inspect {e3_best_ckpt}: {e}")

    print(f"[Global Best State] initial_best_val_psnr={initial_best_val_psnr}, initial_best_val_step={initial_best_val_step}")

    # 5. Build Model, Optimizer, Scheduler, EMA
    seed = cfg.get("seed", 42)
    seed_everything(seed)

    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg["train"])
    scheduler = build_scheduler(optimizer, cfg["train"])
    ema_cfg = cfg["train"].get("ema", {})
    ema = ModelEMA(model, decay=float(ema_cfg.get("decay", 0.999)), device=device) if ema_cfg.get("enabled", False) else None
    criterion = L1Loss()
    amp_enabled, amp_dtype, scaler = setup_amp(cfg["train"].get("amp", "bf16_auto"), device)

    # 6. Load Checkpoint State
    print(f"Loading checkpoint states into model/optimizer/scheduler/EMA from: {resume_ckpt_path}")
    load_checkpoint(
        resume_ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        ema=ema,
        scaler=scaler,
    )
    current_lr = scheduler.get_lr_at_step(start_step) if scheduler is not None else optimizer.param_groups[0]["lr"]
    print(f"--> Resumed successfully at step {start_step} (LR: {current_lr:.8f})")

    if start_step >= 30000:
        print(f"[Done] Checkpoint at step {start_step} has already reached target 30,000 steps!")
        return {"status": "ALREADY_COMPLETED", "step": start_step, "best_val_psnr": initial_best_val_psnr}

    # 7. Prepare Datasets (Strictly split='train' and split='val')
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

    # 8. Volume Commit Callbacks
    def on_val_end(step: int, val_log: Dict[str, Any]):
        print(f"[Volume Commit] Validation completed at step {step}. Committing runs volume...")
        runs_volume.commit()

    def on_ckpt_saved(step: int, ckpt_path: str):
        print(f"[Volume Commit] Checkpoint saved at step {step} ({ckpt_path}). Committing runs volume...")
        runs_volume.commit()

    # 9. Execute Training Loop to 30,000 steps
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
        initial_best_val_psnr=initial_best_val_psnr,
        initial_best_val_step=initial_best_val_step,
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

    # 10. Final Verification: Check raw, EMA, optimizer, and scheduler states
    assert e3_best_ckpt.is_file(), f"Expected best.pt at {e3_best_ckpt}"
    print(f"\n[Verification] Running comprehensive round-trip verification on {e3_best_ckpt}...")

    v_model = build_model(cfg).to(device)
    v_opt = build_optimizer(v_model, cfg["train"])
    v_sched = build_scheduler(v_opt, cfg["train"])
    v_ema = ModelEMA(v_model, decay=float(ema_cfg.get("decay", 0.999)), device=device) if ema_cfg.get("enabled", False) else None

    v_ckpt = load_checkpoint(
        e3_best_ckpt,
        model=v_model,
        optimizer=v_opt,
        scheduler=v_sched,
        ema=v_ema,
    )
    assert "model_state_dict" in v_ckpt and len(v_ckpt["model_state_dict"]) > 0, "Missing model_state_dict in best.pt"
    assert "optimizer_state_dict" in v_ckpt and "param_groups" in v_ckpt["optimizer_state_dict"], "Missing optimizer_state_dict in best.pt"
    assert "scheduler_state_dict" in v_ckpt and "last_step" in v_ckpt["scheduler_state_dict"], "Missing scheduler_state_dict in best.pt"
    assert "ema_state_dict" in v_ckpt and len(v_ckpt["ema_state_dict"]) > 0, "Missing ema_state_dict in best.pt"

    v_model.eval()
    if v_ema is not None:
        v_ema.ema_model.eval()
    dummy_input = torch.zeros(1, 3, 64, 64, device=device)
    with torch.no_grad():
        raw_out = v_model(dummy_input)
        assert raw_out.shape == (1, 3, 256, 256), f"Unexpected raw shape: {raw_out.shape}"
        if v_ema is not None:
            ema_out = v_ema.ema_model(dummy_input)
            assert ema_out.shape == (1, 3, 256, 256), f"Unexpected ema shape: {ema_out.shape}"
    print("[OK] Comprehensive verification passed for best.pt (raw, EMA, optimizer, scheduler).")

    report = {
        "status": "PASS",
        "phase": "E3",
        "resumed_from": str(resume_ckpt_path),
        "start_step": start_step,
        "final_step": 30000,
        "best_val_psnr": train_res.get("best_val_psnr"),
        "best_val_step": train_res.get("best_val_step"),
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
def main(git_commit: str = ""):
    """CLI orchestrator for Phase E3."""
    print("==================================================================")
    print("                 Modal Phase E3 Orchestrator                       ")
    print("==================================================================")
    print("Phase E3 is designed as a deployed cloud workflow.")
    print("To deploy the app to Modal:")
    print("  modal deploy tools/modal_phase_e3_runner.py")
    print("\nTo submit a background training call to the deployed app:")
    print("  python tools/submit_phase_e3.py")
    print("==================================================================")
