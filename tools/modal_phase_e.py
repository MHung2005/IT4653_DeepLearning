"""Modal infrastructure and pipeline runner for Phase E2b: FaceSwinIR on Modal A100-80GB.

Executes sequential gated stages:
1. Remote data preparation & verification (30,000 CelebA-HQ images, official manifest).
2. Stage 1: CUDA synthetic smoke (20 steps, warmup+cosine, EMA, bf16_auto, DropPath).
3. Stage 2: Production real-data profile (100 steps from scratch, batch_size=32, A100-80GB).
4. Stage 3: Functional resume profile (100 -> 120 steps).
5. Stage 4: Pilot training (5,000 optimizer steps, batch_size=32, validation at 1k-5k).
6. Stage 5: Visual inspection on 6 fixed validation samples (easy, typical, hard).
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import modal
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF

# Define modern Modal App
app = modal.App("face-sr-phase-e2b")

# Volumes for remote datasets and outputs
data_volume = modal.Volume.from_name("face-sr-data-v2", create_if_missing=True)
runs_volume = modal.Volume.from_name("face-sr-runs-v2", create_if_missing=True)

VOLUME_MOUNTS = {
    "/workspace/face_sr/data": data_volume,
    "/workspace/face_sr/runs": runs_volume,
}

# Container image with Debian base, Python 3.11, repo source, and dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "pyyaml>=6.0",
        "numpy>=1.22.0",
        "pillow>=9.0.0",
        "tqdm>=4.64.0",
        "pandas>=1.5.0",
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


def compute_file_sha256(file_path: Path | str) -> str:
    """Compute standard SHA-256 hex digest for a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()


# -----------------------------------------------------------------------------
# Function 1: Remote Data Preparation & Verification
# -----------------------------------------------------------------------------
@app.function(image=image, volumes=VOLUME_MOUNTS, timeout=1800)
def prepare_remote_data_fn(git_commit: str) -> Dict[str, Any]:
    """Extract CelebA-HQ tar archive if needed and verify dataset integrity."""
    os.environ["FACE_SR_GIT_COMMIT"] = git_commit
    data_dir = Path("/workspace/face_sr/data")
    img_dir = data_dir / "CelebAMask-HQ" / "CelebA-HQ-img"
    tar_path = data_dir / "celeba_hq.tar"
    manifest_path = data_dir / "splits" / "manifest.csv"

    print("=== Phase E2b: Remote Data Preparation & Verification ===")
    print(f"Data directory: {data_dir}")

    # 1. Unpack tarball if image directory is missing or incomplete
    current_img_count = len(list(img_dir.glob("*.jpg"))) if img_dir.is_dir() else 0
    print(f"Current images in {img_dir}: {current_img_count}")

    if current_img_count < 30000:
        if not tar_path.is_file():
            raise FileNotFoundError(
                f"Image folder incomplete ({current_img_count} images) and tar archive not found at {tar_path}"
            )
        print(f"Extracting {tar_path} into {data_dir / 'CelebAMask-HQ'}...")
        extract_parent = data_dir / "CelebAMask-HQ"
        extract_parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["tar", "-xf", str(tar_path), "-C", str(extract_parent)])
        print("Extraction complete. Removing temporary tarball to save volume space...")
        try:
            tar_path.unlink()
        except Exception as e:
            print(f"Note: Could not unlink tarball ({e}); continuing.")
        data_volume.commit()

    # 2. Verify total images
    total_images = len(list(img_dir.glob("*.jpg")))
    print(f"Total .jpg images verified: {total_images}")
    if total_images != 30000:
        raise ValueError(f"Expected 30,000 images in {img_dir}, found {total_images}")

    # 3. Verify manifest checksum
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Official manifest missing at {manifest_path}")
    manifest_sha = compute_file_sha256(manifest_path)
    expected_sha = "f970543de6a055815e41166c13e188d130d694433a02d3d69d2e232b7b9dfe40"
    print(f"Manifest SHA-256: {manifest_sha}")
    if manifest_sha != expected_sha:
        raise ValueError(f"Manifest SHA mismatch: expected {expected_sha}, got {manifest_sha}")

    # 4. Verify split row counts and file existence without touching test images
    train_count = 0
    val_count = 0
    test_count = 0

    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row.get("split")
            img_id = row.get("image_id")
            if split == "train":
                train_count += 1
                img_file = img_dir / f"{img_id}.jpg"
                if not img_file.is_file():
                    raise FileNotFoundError(f"Train image missing: {img_file}")
            elif split == "val":
                val_count += 1
                img_file = img_dir / f"{img_id}.jpg"
                if not img_file.is_file():
                    raise FileNotFoundError(f"Val image missing: {img_file}")
            elif split == "test":
                test_count += 1
                # Invariant: Never access, open, or evaluate test split images!

    print(f"Manifest splits: train={train_count}, val={val_count}, test={test_count}")
    if train_count != 24183:
        raise ValueError(f"Expected 24,183 train rows, found {train_count}")
    if val_count != 2993:
        raise ValueError(f"Expected 2,993 val rows, found {val_count}")
    if test_count != 2824:
        raise ValueError(f"Expected 2,824 test rows, found {test_count}")

    # Spot check sample train and val images with PIL
    sample_train = img_dir / "0.jpg"
    with Image.open(sample_train) as im:
        im.verify()
    print("[OK] Sample train image verified successfully with PIL.")

    data_volume.commit()
    report = {
        "status": "PASS",
        "total_images": total_images,
        "manifest_sha256": manifest_sha,
        "train_images": train_count,
        "val_images": val_count,
        "test_images": test_count,
        "test_split_accessed": False,
    }
    return report


# -----------------------------------------------------------------------------
# Function 2: Stage 1 CUDA Synthetic Smoke
# -----------------------------------------------------------------------------
@app.function(image=image, gpu="A100-80GB", volumes=VOLUME_MOUNTS, timeout=900)
def stage1_cuda_smoke_fn(git_commit: str) -> Dict[str, Any]:
    """Execute Stage 1: CUDA synthetic smoke on A100-80GB."""
    os.environ["FACE_SR_GIT_COMMIT"] = git_commit
    out_dir = Path("/workspace/face_sr/runs/phase_e2b/gpu_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase E2b Stage 1: CUDA Synthetic Smoke (A100-80GB) ===")
    assert torch.cuda.is_available(), "CUDA device is not available in container!"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU device: {gpu_name}")

    cmd = [
        "python",
        "tools/smoke_swinir.py",
        "--steps", "20",
        "--device", "cuda",
        "--out-dir", str(out_dir),
    ]
    subprocess.check_call(cmd)

    report_path = out_dir / "gpu_smoke_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"GPU smoke report not generated at {report_path}")

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    # Check Stage 1 gates
    if report.get("status") != "PASS":
        raise RuntimeError(f"Stage 1 Gate Failure: status is {report.get('status')}")
    if report.get("final_loss", 1.0) >= report.get("initial_loss", 0.0):
        print(f"[WARN] Loss did not strictly decrease: {report.get('initial_loss')} -> {report.get('final_loss')}")
    if not report.get("resume_equivalence_verified", False):
        raise RuntimeError("Stage 1 Gate Failure: resume_equivalence_verified is False")
    if not report.get("reload_verified", False):
        raise RuntimeError("Stage 1 Gate Failure: reload_verified is False")

    # Check train_metrics.jsonl events
    jsonl_path = out_dir / "train_metrics.jsonl"
    with open(jsonl_path, "r", encoding="utf-8") as f:
        events = [json.loads(line).get("event") for line in f if line.strip()]
    assert "train" in events, "train_metrics.jsonl missing train event"
    assert "validation" in events, "train_metrics.jsonl missing validation event"
    assert "resume" in events, "train_metrics.jsonl missing resume event"

    peak_vram = report.get("peak_vram_mb")
    print(f"[OK] Stage 1 Smoke Gates PASSED! Peak VRAM: {peak_vram} MB")

    runs_volume.commit()
    return report


# -----------------------------------------------------------------------------
# Function 3: Stage 2 Production Real-Data Profile (100 steps)
# -----------------------------------------------------------------------------
@app.function(image=image, gpu="A100-80GB", volumes=VOLUME_MOUNTS, timeout=1200)
def stage2_production_profile_fn(git_commit: str) -> Dict[str, Any]:
    """Execute Stage 2: Production Real-Data Profile (100 steps, batch_size=32)."""
    os.environ["FACE_SR_GIT_COMMIT"] = git_commit
    out_dir = Path("/workspace/face_sr/runs/phase_e2b/profile")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase E2b Stage 2: Production Real-Data Profile (100 steps, A100-80GB) ===")
    assert torch.cuda.is_available(), "CUDA device is not available!"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU device: {gpu_name}")

    # Capture initial nvidia-smi snapshot
    nvidia_smi_init = subprocess.check_output(["nvidia-smi"]).decode()
    print("Initial nvidia-smi:")
    print(nvidia_smi_init)

    # Run 100 training steps using src/face_sr/train.py
    cmd = [
        "python",
        "-m", "face_sr.train",
        "--config", "configs/face_swinir.yaml",
        "--checkpoint-dir", str(out_dir),
        "--steps", "100",
        "--batch-size", "32",
        "--val-interval", "1000",
        "--checkpoint-interval", "100",
        "--log-interval", "10",
    ]
    t0 = time.time()
    subprocess.check_call(cmd)
    total_time = time.time() - t0

    # Capture post-training nvidia-smi snapshot
    nvidia_smi_post = subprocess.check_output(["nvidia-smi"]).decode()

    # Parse train_metrics.jsonl
    jsonl_path = out_dir / "train_metrics.jsonl"
    with open(jsonl_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    train_records = [r for r in records if r.get("event") == "train"]
    if not train_records:
        raise RuntimeError("No train records found in train_metrics.jsonl")

    # Measure throughput excluding initial step 10 warmup/allocation
    vram_peaks = [r["peak_gpu_memory_mb"] for r in train_records if r.get("peak_gpu_memory_mb") is not None]
    max_vram_peak = max(vram_peaks) if vram_peaks else 0.0

    # Timing from step 20 to step 100
    if len(train_records) >= 3:
        t_start = train_records[1]["elapsed_train_seconds"]
        t_end = train_records[-1]["elapsed_train_seconds"]
        steps_delta = train_records[-1]["step"] - train_records[1]["step"]
        steady_steps_per_sec = steps_delta / max(1e-6, t_end - t_start)
    else:
        steady_steps_per_sec = 100.0 / max(1e-6, total_time)

    ms_per_step = round((1.0 / steady_steps_per_sec) * 1000, 2)
    samples_per_sec = round(steady_steps_per_sec * 32, 2)
    est_pilot_5k_mins = round((5000 / steady_steps_per_sec) / 60, 2)
    est_full_200k_hours = round((200000 / steady_steps_per_sec) / 3600, 2)

    initial_loss = train_records[0]["train_loss"]
    final_loss = train_records[-1]["train_loss"]

    # Verify Stage 2 gates
    # Gate 1: VRAM peak < 90% of 80GB (72,000 MB)
    if max_vram_peak > 72000:
        raise RuntimeError(f"Stage 2 Gate Failure: Peak VRAM {max_vram_peak} MB exceeds 72,000 MB limit")

    # Gate 2: No NaN or Inf in loss
    for r in train_records:
        loss_val = r["train_loss"]
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Stage 2 Gate Failure: Non-finite loss encountered: {loss_val}")

    # Gate 3: Checkpoint at step 100 exists
    last_ckpt = out_dir / "last.pt"
    if not last_ckpt.is_file():
        raise FileNotFoundError(f"Stage 2 Gate Failure: last.pt not found at {last_ckpt}")

    report = {
        "status": "PASS",
        "gpu_name": gpu_name,
        "steps_profiled": 100,
        "batch_size": 32,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "vram_peak_mb": max_vram_peak,
        "vram_limit_mb": 72000,
        "vram_headroom_mb": round(80000 - max_vram_peak, 2),
        "steps_per_second": round(steady_steps_per_sec, 2),
        "ms_per_step": ms_per_step,
        "samples_per_second": samples_per_sec,
        "estimated_pilot_5k_minutes": est_pilot_5k_mins,
        "estimated_full_200k_hours": est_full_200k_hours,
        "nvidia_smi_post": nvidia_smi_post,
        "checkpoint_step_100": str(last_ckpt),
        "test_split_accessed": False,
    }

    report_path = out_dir / "profile_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Saved profile report: {report_path}")

    runs_volume.commit()
    return report


# -----------------------------------------------------------------------------
# Function 4: Stage 3 Functional Resume Profile (100 -> 120 steps)
# -----------------------------------------------------------------------------
@app.function(image=image, gpu="A100-80GB", volumes=VOLUME_MOUNTS, timeout=900)
def stage3_resume_profile_fn(git_commit: str) -> Dict[str, Any]:
    """Execute Stage 3: Functional Resume Profile (100 -> 120 steps)."""
    os.environ["FACE_SR_GIT_COMMIT"] = git_commit
    profile_dir = Path("/workspace/face_sr/runs/phase_e2b/profile")
    resume_ckpt = profile_dir / "last.pt"
    if not resume_ckpt.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")

    print("=== Phase E2b Stage 3: Functional Resume Profile (100 -> 120 steps) ===")

    # Train from step 100 to 120
    cmd = [
        "python",
        "-m", "face_sr.train",
        "--config", "configs/face_swinir.yaml",
        "--checkpoint-dir", str(profile_dir),
        "--resume", str(resume_ckpt),
        "--steps", "120",
        "--batch-size", "32",
        "--val-interval", "1000",
        "--checkpoint-interval", "20",
        "--log-interval", "10",
    ]
    subprocess.check_call(cmd)

    # Verify Stage 3 gates
    jsonl_path = profile_dir / "train_metrics.jsonl"
    with open(jsonl_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    resume_records = [r for r in records if r.get("event") == "resume"]
    if not resume_records:
        raise RuntimeError("Stage 3 Gate Failure: No resume event found in train_metrics.jsonl")

    last_resume = resume_records[-1]
    if last_resume.get("resumed_from_step") != 100:
        raise RuntimeError(f"Stage 3 Gate Failure: Expected resumed_from_step=100, got {last_resume.get('resumed_from_step')}")

    # Check step 120 train record and LR continuity
    train_120 = [r for r in records if r.get("event") == "train" and r.get("step") == 120]
    if not train_120:
        raise RuntimeError("Stage 3 Gate Failure: Step 120 train record missing in train_metrics.jsonl")

    lr_120 = train_120[-1]["learning_rate"]
    print(f"Learning rate at step 120: {lr_120:.8f}")

    # In WarmupCosine: lr starts at min_lr (1e-6) and ramps to 2e-4 over 2000 steps.
    # At step 100: ~1.095e-5. At step 120: ~1.294e-5.
    if lr_120 <= 1e-6 or lr_120 > 2e-4:
        raise RuntimeError(f"Stage 3 Gate Failure: LR at step 120 ({lr_120}) is outside expected warmup range")

    last_ckpt_120 = profile_dir / "checkpoint_step_120.pt"
    if not last_ckpt_120.is_file():
        last_ckpt_120 = profile_dir / "last.pt"

    report = {
        "status": "PASS",
        "resumed_from_step": 100,
        "final_step": 120,
        "learning_rate_step_120": lr_120,
        "resume_event_verified": True,
        "checkpoint_step_120": str(last_ckpt_120),
        "test_split_accessed": False,
    }

    report_path = profile_dir / "resume_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Saved resume report: {report_path}")

    runs_volume.commit()
    return report


# -----------------------------------------------------------------------------
# Function 5: Stage 4 Pilot Training (5,000 Optimizer Steps)
# -----------------------------------------------------------------------------
@app.function(image=image, gpu="A100-80GB", cpu=8.0, volumes=VOLUME_MOUNTS, timeout=18000)
def stage4_pilot_5k_fn(git_commit: str) -> Dict[str, Any]:
    """Execute Stage 4: Pilot training from scratch (step 0 -> 5,000, batch_size=32)."""
    os.environ["FACE_SR_GIT_COMMIT"] = git_commit
    out_dir = Path("/workspace/face_sr/runs/phase_e2b/pilot_5k_b32")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure clean scratch directory
    for fname in ["train_metrics.jsonl", "best.pt", "last.pt", "pilot_report.json"]:
        fpath = out_dir / fname
        if fpath.exists():
            fpath.unlink()

    print("=== Phase E2b Stage 4: Pilot Training (5,000 steps, batch_size=32, A100-80GB) ===")
    assert torch.cuda.is_available(), "CUDA device is not available!"

    from face_sr.config import load_config, validate_config
    from face_sr.data.dataset import FaceSRDataset
    from face_sr.data.manifest import compute_manifest_checksum
    from face_sr.ema import ModelEMA
    from face_sr.losses import L1Loss
    from face_sr.models.registry import build_model
    from face_sr.optim import build_optimizer, build_scheduler
    from face_sr.seed import seed_everything
    from face_sr.train import load_checkpoint, seed_worker, setup_amp, train_steps

    cfg = load_config("configs/face_swinir.yaml")
    cfg["train"]["steps"] = 5000
    cfg["train"]["batch_size"] = 32
    cfg["train"]["val_interval"] = 1000
    cfg["train"]["checkpoint_interval"] = 1000
    cfg["train"]["log_interval"] = 100
    validate_config(cfg)

    seed = cfg.get("seed", 42)
    seed_everything(seed)
    device = torch.device("cuda")

    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg["train"])
    scheduler = build_scheduler(optimizer, cfg["train"])
    ema_cfg = cfg["train"].get("ema", {})
    ema = ModelEMA(model, decay=float(ema_cfg.get("decay", 0.999)), device=device) if ema_cfg.get("enabled", False) else None
    criterion = L1Loss()
    amp_enabled, amp_dtype, scaler = setup_amp(cfg["train"].get("amp", "bf16_auto"), device)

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

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Volume commit callbacks
    def on_val_end(step: int, val_log: Dict[str, Any]):
        print(f"[Volume Commit] Validation completed at step {step}. Committing volume...")
        runs_volume.commit()

    def on_ckpt_saved(step: int, ckpt_path: str):
        print(f"[Volume Commit] Checkpoint saved at step {step} ({ckpt_path}). Committing volume...")
        runs_volume.commit()

    # Execute training loop
    t0 = time.time()
    train_res = train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=5000,
        device=device,
        val_loader=val_loader,
        val_interval=1000,
        checkpoint_interval=2500,
        checkpoint_dir=out_dir,
        config=cfg,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        scaler=scaler,
        manifest_checksum=manifest_checksum,
        ema=ema,
        scheduler=scheduler,
        log_interval=50,
        post_validation_callback=on_val_end,
        post_checkpoint_callback=on_ckpt_saved,
    )
    total_train_secs = time.time() - t0

    # Parse and compile validation table from train_metrics.jsonl
    jsonl_path = out_dir / "train_metrics.jsonl"
    with open(jsonl_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    val_records = [r for r in records if r.get("event") == "validation"]
    print(f"\nCompleted {len(val_records)} validation evaluations across 5,000 steps.")

    # Strict reload verification on best.pt
    best_ckpt_path = out_dir / "best.pt"
    if not best_ckpt_path.is_file():
        raise FileNotFoundError(f"best.pt checkpoint not found at {best_ckpt_path}")
    best_sha = compute_file_sha256(best_ckpt_path)

    last_ckpt_path = out_dir / "last.pt"
    last_sha = compute_file_sha256(last_ckpt_path) if last_ckpt_path.is_file() else None

    # Verify best checkpoint reloads strictly
    test_reload = build_model(cfg).to(device)
    load_checkpoint(best_ckpt_path, model=test_reload)
    test_reload.eval()
    dummy_input = torch.zeros(1, 3, 64, 64, device=device)
    with torch.no_grad():
        test_out = test_reload(dummy_input)
    assert test_out.shape == (1, 3, 256, 256), f"Reloaded output shape mismatch: {test_out.shape}"
    print("[OK] Strict reload verification passed for best.pt.")

    report = {
        "status": "PASS",
        "steps_completed": 5000,
        "batch_size": 32,
        "total_train_seconds": round(total_train_secs, 2),
        "best_val_psnr": train_res.get("best_val_psnr"),
        "best_checkpoint_sha256": best_sha,
        "last_checkpoint_sha256": last_sha,
        "validation_records": val_records,
        "test_split_accessed": False,
    }

    report_path = out_dir / "pilot_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    # Also save to parent runs/phase_e2b/pilot_report.json for root access
    alt_report_path = out_dir.parent / "pilot_report.json"
    with open(alt_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Saved pilot report: {report_path} and {alt_report_path}")

    runs_volume.commit()
    return report


# -----------------------------------------------------------------------------
# Function 6: Stage 5 Visual Inspection on Fixed Validation Samples
# -----------------------------------------------------------------------------
@app.function(image=image, gpu="A100-80GB", cpu=8.0, volumes=VOLUME_MOUNTS, timeout=1800)
def stage5_validation_visuals_fn(git_commit: str) -> Dict[str, Any]:
    """Execute Stage 5: Visual Inspection on 6 fixed validation samples."""
    os.environ["FACE_SR_GIT_COMMIT"] = git_commit
    out_dir = Path("/workspace/face_sr/runs/phase_e2b/val_examples")
    out_dir.mkdir(parents=True, exist_ok=True)
    alt_out_dir = Path("/workspace/face_sr/runs/phase_e2b/pilot_5k_b32/val_examples")
    alt_out_dir.mkdir(parents=True, exist_ok=True)

    pilot_dir = Path("/workspace/face_sr/runs/phase_e2b/pilot_5k_b32")
    swin_ckpt_path = pilot_dir / "best.pt"
    base_ckpt_path = Path("/workspace/face_sr/data/final_baseline/best.pt")

    if not swin_ckpt_path.is_file():
        raise FileNotFoundError(f"FaceSwinIR best.pt not found: {swin_ckpt_path}")
    if not base_ckpt_path.is_file():
        raise FileNotFoundError(f"Baseline best.pt not found: {base_ckpt_path}")

    print("=== Phase E2b Stage 5: Visual Inspection on Validation Samples ===")
    assert torch.cuda.is_available(), "CUDA device is not available!"
    device = torch.device("cuda")

    from face_sr.config import load_config
    from face_sr.data.dataset import FaceSRDataset
    from face_sr.data.degrade import bicubic_upsample
    from face_sr.inference import select_checkpoint_weights
    from face_sr.metrics import calculate_psnr, calculate_ssim
    from face_sr.models.registry import build_model
    from face_sr.train import load_checkpoint

    # Load FaceSwinIR model with EMA weights
    swin_cfg = load_config("configs/face_swinir.yaml")
    swin_model = build_model(swin_cfg).to(device)
    swin_ckpt = torch.load(swin_ckpt_path, map_location="cpu", weights_only=False)
    swin_weights, swin_source = select_checkpoint_weights(swin_ckpt, weights_mode="auto")
    swin_model.load_state_dict(swin_weights)
    swin_model.eval()
    print(f"Loaded FaceSwinIR weights using source: '{swin_source}'")

    # Load ResidualSmall baseline model
    base_cfg = load_config("configs/final_baseline.yaml")
    base_model = build_model(base_cfg).to(device)
    load_checkpoint(base_ckpt_path, model=base_model)
    base_model.eval()
    print("Loaded ResidualSmall baseline checkpoint.")

    manifest_path = Path(swin_cfg["data"]["manifests_root"]) / "manifest.csv"
    val_dataset = FaceSRDataset(
        images_root=swin_cfg["data"]["images_root"],
        manifest_path=manifest_path,
        split="val",
    )
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=8)

    # Evaluate validation split to rank per-image loss with FaceSwinIR
    print(f"Evaluating {len(val_dataset)} validation images to rank reconstruction loss...")
    val_results = []
    criterion = torch.nn.L1Loss(reduction="none")

    with torch.no_grad():
        for b_idx, batch in enumerate(val_loader):
            lr = batch["lr"].to(device)
            hr = batch["hr"].to(device)
            img_ids = batch["image_id"]

            sr = swin_model(lr).clamp(0.0, 1.0)
            # Per-image mean L1 loss
            loss_per_img = criterion(sr, hr).mean(dim=[1, 2, 3]).cpu().tolist()
            _, psnr_per_img = calculate_psnr(sr, hr, crop_border=4)
            _, ssim_per_img = calculate_ssim(sr, hr, crop_border=4)

            for i, i_id in enumerate(img_ids):
                val_results.append({
                    "image_id": int(i_id),
                    "l1_loss": loss_per_img[i],
                    "swin_psnr": psnr_per_img[i],
                    "swin_ssim": ssim_per_img[i],
                })

    # Sort by L1 loss
    val_results.sort(key=lambda x: x["l1_loss"])
    n_total = len(val_results)

    # Pick 2 lowest loss (easy), 2 median loss (typical), 2 highest loss (hard)
    easy_samples = val_results[:2]
    mid_idx = n_total // 2
    typical_samples = val_results[mid_idx:mid_idx + 2]
    hard_samples = val_results[-2:]

    selected = [
        ("easy", easy_samples[0]),
        ("easy", easy_samples[1]),
        ("typical", typical_samples[0]),
        ("typical", typical_samples[1]),
        ("hard", hard_samples[0]),
        ("hard", hard_samples[1]),
    ]

    selected_ids = [s[1]["image_id"] for s in selected]
    print(f"Selected 6 validation samples: {selected_ids}")

    # Generate 4-panel comparison images for the 6 samples
    panel_images: List[Image.Image] = []
    sample_metrics_list = []

    # Map image_id to index in val_dataset
    id_to_idx = {int(row["image_id"]): idx for idx, row in val_dataset.manifest.iterrows()}

    for category, s_info in selected:
        s_id = s_info["image_id"]
        dataset_idx = id_to_idx[s_id]
        sample = val_dataset[dataset_idx]

        lr_tensor = sample["lr"].unsqueeze(0).to(device)
        hr_tensor = sample["hr"].unsqueeze(0).to(device)

        with torch.no_grad():
            bicubic_tensor = bicubic_upsample(lr_tensor).clamp(0.0, 1.0)
            base_sr_tensor = base_model(lr_tensor).clamp(0.0, 1.0)
            swin_sr_tensor = swin_model(lr_tensor).clamp(0.0, 1.0)

            bic_p, _ = calculate_psnr(bicubic_tensor, hr_tensor, crop_border=4)
            bic_s, _ = calculate_ssim(bicubic_tensor, hr_tensor, crop_border=4)
            base_p, _ = calculate_psnr(base_sr_tensor, hr_tensor, crop_border=4)
            base_s, _ = calculate_ssim(base_sr_tensor, hr_tensor, crop_border=4)
            swin_p, _ = calculate_psnr(swin_sr_tensor, hr_tensor, crop_border=4)
            swin_s, _ = calculate_ssim(swin_sr_tensor, hr_tensor, crop_border=4)

        sample_metrics_list.append({
            "category": category,
            "image_id": s_id,
            "bicubic_psnr": round(float(bic_p), 2),
            "bicubic_ssim": round(float(bic_s), 4),
            "baseline_psnr": round(float(base_p), 2),
            "baseline_ssim": round(float(base_s), 4),
            "swinir_psnr": round(float(swin_p), 2),
            "swinir_ssim": round(float(swin_s), 4),
            "gain_over_bicubic_db": round(float(swin_p - bic_p), 2),
            "gain_over_baseline_db": round(float(swin_p - base_p), 2),
        })

        lr_nearest_tensor = torch.nn.functional.interpolate(lr_tensor, scale_factor=4, mode="nearest")

        # Concatenate 5 panels: LR Nearest | Bicubic | ResidualSmall | FaceSwinIR | Ground Truth
        panels = torch.cat([
            lr_nearest_tensor[0].cpu(),
            bicubic_tensor[0].cpu(),
            base_sr_tensor[0].cpu(),
            swin_sr_tensor[0].cpu(),
            hr_tensor[0].cpu(),
        ], dim=-1)
        img = TF.to_pil_image(panels)

        # Draw banner
        banner_h = 36
        canvas = Image.new("RGB", (1280, 256 + banner_h), color=(25, 25, 25))
        canvas.paste(img, (0, banner_h))
        draw = ImageDraw.Draw(canvas)

        labels = [
            "1. LR Nearest",
            f"2. Bicubic ({bic_p:.2f}dB / {bic_s:.4f})",
            f"3. ResidualSmall ({base_p:.2f}dB / {base_s:.4f})",
            f"4. FaceSwinIR EMA ({swin_p:.2f}dB / {swin_s:.4f})",
            f"5. Target HR [ID: {s_id} ({category})]",
        ]
        for col_idx, lbl in enumerate(labels):
            x = col_idx * 256 + 8
            y = 10
            draw.text((x, y), lbl, fill=(240, 240, 240))

        out_img_path = out_dir / f"val_compare_id_{s_id}.png"
        canvas.save(out_img_path)
        alt_img_path = alt_out_dir / f"val_compare_id_{s_id}.png"
        canvas.save(alt_img_path)
        panel_images.append(canvas)
        print(f"Saved comparison panel: {out_img_path}")

    # Combine into master 6-row grid
    if panel_images:
        grid_w = panel_images[0].width
        row_h = panel_images[0].height
        grid_h = row_h * len(panel_images)
        master_grid = Image.new("RGB", (grid_w, grid_h))
        for r_idx, p_img in enumerate(panel_images):
            master_grid.paste(p_img, (0, r_idx * row_h))
        grid_path = out_dir / "val_comparison_grid.png"
        master_grid.save(grid_path)
        alt_grid_path = alt_out_dir / "val_comparison_grid.png"
        master_grid.save(alt_grid_path)
        print(f"[OK] Saved master comparison grid to: {grid_path} and {alt_grid_path}")

    report = {
        "status": "PASS",
        "selected_samples": sample_metrics_list,
        "master_grid": str(out_dir / "val_comparison_grid.png"),
        "test_split_accessed": False,
    }
    report_path = out_dir / "visuals_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    alt_report_path = alt_out_dir / "visuals_report.json"
    with open(alt_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    runs_volume.commit()
    return report


# -----------------------------------------------------------------------------
# Local Entrypoint for CLI Execution
# -----------------------------------------------------------------------------
@app.local_entrypoint()
def main(stage: str = "all", git_commit: str = ""):
    """Run Phase E2b stages on Modal sequentially with strict gating."""
    if not git_commit:
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            ).decode().strip()
        except Exception:
            git_commit = "unknown"

    print("==================================================================")
    print("      Modal Phase E2b Runner: Gated GPU Profiling & Pilot 5k      ")
    print(f"Git Commit Provenance: {git_commit}")
    print(f"Stage Selected       : {stage}")
    print("==================================================================")

    # 1. Remote data preparation & verification
    if stage in ("data", "all"):
        print("\n>>> Running Remote Data Preparation & Verification...")
        data_res = prepare_remote_data_fn.remote(git_commit)
        print(f"Data Prep Result: {data_res['status']} | Verified {data_res['total_images']} images")

    # 2. Stage 1: CUDA synthetic smoke
    if stage in ("smoke", "all"):
        print("\n>>> Running Stage 1: CUDA Synthetic Smoke (20 steps, A100-80GB)...")
        smoke_res = stage1_cuda_smoke_fn.remote(git_commit)
        print(f"Stage 1 Result: {smoke_res['status']} | Peak VRAM: {smoke_res.get('peak_vram_mb')} MB")

    # 3. Stage 2: Production real-data profile
    if stage in ("profile", "all"):
        print("\n>>> Running Stage 2: Production Profile (100 steps, batch_size=32)...")
        prof_res = stage2_production_profile_fn.remote(git_commit)
        print(f"Stage 2 Result: {prof_res['status']} | Peak VRAM: {prof_res['vram_peak_mb']} MB | Throughput: {prof_res['steps_per_second']} steps/s")

    # 4. Stage 3: Functional resume profile
    if stage in ("resume", "all"):
        print("\n>>> Running Stage 3: Functional Resume Profile (100 -> 120 steps)...")
        res_res = stage3_resume_profile_fn.remote(git_commit)
        print(f"Stage 3 Result: {res_res['status']} | LR step 120: {res_res['learning_rate_step_120']:.8f}")

    # 5. Stage 4: Pilot training (5,000 steps)
    if stage in ("pilot", "pilot_full", "all"):
        print("\n>>> Running Stage 4: Pilot Training (5,000 steps, batch_size=32)...")
        pilot_res = stage4_pilot_5k_fn.remote(git_commit)
        print(f"Stage 4 Result: {pilot_res['status']} | Best Val PSNR: {pilot_res['best_val_psnr']:.2f} dB")

    # 6. Stage 5: Visual inspection on validation samples
    if stage in ("visuals", "pilot_full", "all"):
        print("\n>>> Running Stage 5: Visual Inspection on 6 Validation Samples...")
        vis_res = stage5_validation_visuals_fn.remote(git_commit)
        print(f"Stage 5 Result: {vis_res['status']} | Processed {len(vis_res['selected_samples'])} samples")

    print("\n==================================================================")
    print("          Phase E2b Modal Pipeline Execution Finished!            ")
    print("==================================================================")
