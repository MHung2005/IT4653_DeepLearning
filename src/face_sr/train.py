"""Training pipeline and checkpointing for Face Super-Resolution."""

import argparse
import collections.abc
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from face_sr.config import load_config, validate_config
from face_sr.data.dataset import FaceSRDataset
from face_sr.data.manifest import compute_manifest_checksum
from face_sr.ema import ModelEMA
from face_sr.losses import L1Loss
from face_sr.metrics import calculate_psnr, calculate_ssim
from face_sr.models.registry import build_model
from face_sr.optim import build_optimizer, build_scheduler
from face_sr.seed import get_environment_report, get_git_commit_hash, seed_everything


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: Dict[str, Any],
    save_path: str | Path,
    val_psnr: Optional[float] = None,
    val_step: Optional[int] = None,
    best_val_psnr: Optional[float] = None,
    best_val_step: Optional[int] = None,
    last_val_psnr: Optional[float] = None,
    last_val_step: Optional[int] = None,
    seed: int = 42,
    manifest_checksum: Optional[str] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    train_time_seconds: Optional[float] = None,
    ema: Optional[Any] = None,
    scheduler: Optional[Any] = None,
) -> None:
    """Save model, optimizer, step, validation metrics, config, commit, EMA, and scheduler metadata."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint: Dict[str, Any] = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_psnr": val_psnr,
        "val_step": val_step,
        "best_val_psnr": best_val_psnr,
        "best_val_step": best_val_step,
        "last_val_psnr": last_val_psnr,
        "last_val_step": last_val_step,
        "config": config,
        "seed": seed,
        "git_commit": get_git_commit_hash(),
        "manifest_checksum": manifest_checksum,
        "train_time_seconds": round(train_time_seconds, 2) if train_time_seconds is not None else None,
        "environment": get_environment_report(),
    }
    if ema is not None:
        checkpoint["ema_state_dict"] = ema.state_dict() if hasattr(ema, "state_dict") else ema
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None and scaler.is_enabled():
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    torch.save(checkpoint, save_path)


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    ema: Optional[Any] = None,
    scheduler: Optional[Any] = None,
) -> Dict[str, Any]:
    """Load checkpoint weights and optionally restore optimizer, scaler, EMA, and scheduler states."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            print("[WARN] No optimizer_state_dict in checkpoint; skipping optimizer state restore.")

    if scaler is not None and scaler.is_enabled():
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        else:
            print("[WARN] No scaler_state_dict in checkpoint; skipping scaler restore.")

    if ema is not None:
        if "ema_state_dict" in checkpoint and checkpoint["ema_state_dict"] is not None:
            ema.load_state_dict(checkpoint["ema_state_dict"])
            print("[INFO] Restored EMA state from checkpoint.")
        else:
            print("[WARN] No ema_state_dict found in checkpoint; fallback: EMA initialized from restored online model.")
            if hasattr(ema, "ema_model"):
                ema.ema_model.load_state_dict(model.state_dict())

    if scheduler is not None:
        if "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print("[INFO] Restored scheduler state from checkpoint.")
        else:
            print("[WARN] No scheduler_state_dict found in checkpoint; fallback: keeping existing scheduler state.")

    return checkpoint


def initialize_from_ema_checkpoint(model: nn.Module, checkpoint_path: str | Path) -> Dict[str, Any]:
    """Initialize a fresh training run strictly from EMA weights, without old optimizer state."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"EMA initialization checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("ema_state_dict")
    if state is None:
        raise ValueError(f"Checkpoint has no ema_state_dict: {path}")
    model.load_state_dict(state, strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(), "source_step": checkpoint.get("step")}


def apply_ema_initialization(
    model: nn.Module,
    cfg: Dict[str, Any],
    checkpoint_path: str | Path,
) -> Dict[str, Any]:
    """Initialize model weights strictly from checkpoint EMA for a new training run.

    This begins a fresh run: optimizer, scheduler, and step count start from 0.
    Stores source checkpoint metadata in cfg['train']['initialization'].
    """
    source = initialize_from_ema_checkpoint(model, checkpoint_path)
    cfg["train"]["initialization"] = {"weights": "ema", **source}
    print(f"[Init-EMA] Initialized model strictly from EMA at step {source['source_step']} (SHA-256: {source['sha256']})")
    return source


def resume_training_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: Dict[str, Any],
    scaler: Optional[torch.amp.GradScaler] = None,
    ema: Optional[Any] = None,
    scheduler: Optional[Any] = None,
) -> Tuple[int, Optional[float], Optional[int]]:
    """Resume an existing training run from checkpoint, preserving optimizer/scheduler and source provenance.

    Returns:
        (start_step, resumed_best_val_psnr, resumed_best_val_step)
    """
    print(f"Resuming from checkpoint: {checkpoint_path}")
    ckpt = load_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        ema=ema,
        scheduler=scheduler,
    )

    if cfg["data"].get("train_degradation") == "sparnet_hd":
        previous = ckpt.get("config") or {}
        previous_mode = previous.get("data", {}).get("train_degradation", "track_a")
        if previous_mode != "sparnet_hd":
            raise ValueError("Cannot resume a Track A checkpoint as SPARNetHD-style fine-tuning; use --init-ema")

    # Preserve provenance of the source initialization if present
    previous_init = (ckpt.get("config") or {}).get("train", {}).get("initialization")
    if previous_init is not None:
        cfg["train"]["initialization"] = previous_init

    start_step = ckpt.get("step", 0)
    resumed_best_val_psnr = ckpt.get("best_val_psnr")
    resumed_best_val_step = ckpt.get("best_val_step")
    print(f"Restored model and optimizer at step {start_step} (Resumed Best Val PSNR: {resumed_best_val_psnr})")
    return start_step, resumed_best_val_psnr, resumed_best_val_step


def build_train_val_datasets(
    cfg: Dict[str, Any],
    synthetic: bool = False,
) -> Tuple[FaceSRDataset, FaceSRDataset, Optional[str]]:
    """Build train and validation datasets from config.

    Validation dataset always uses standard Track A degradation.
    Training dataset uses cfg['data']['train_degradation'] ('track_a' or 'sparnet_hd').

    Returns:
        (train_dataset, val_dataset, manifest_checksum)
    """
    data_cfg = cfg["data"]
    train_deg = data_cfg.get("train_degradation", "track_a")
    track_a_prob = float(data_cfg.get("track_a_probability", 0.2))
    sparnet_cfg = data_cfg.get("sparnet_hd")

    if synthetic:
        print("[INFO] Synthetic fixture mode explicitly enabled.")
        train_dataset = FaceSRDataset(
            synthetic=True,
            synthetic_num_images=8,
            synthetic_split=True,
            split="train",
            train_degradation=train_deg,
            track_a_probability=track_a_prob,
            sparnet_hd_config=sparnet_cfg,
        )
        val_dataset = FaceSRDataset(
            synthetic=True,
            synthetic_num_images=8,
            synthetic_split=True,
            split="val",
        )
        manifest_checksum = None
    else:
        images_root = data_cfg.get("images_root")
        if not images_root or not Path(images_root).is_dir():
            raise ValueError(
                f"Missing or invalid data.images_root: '{images_root}'. "
                "Specify a valid images_root in the config or pass --synthetic for test fixture mode."
            )
        manifest_path = Path(data_cfg["manifests_root"]) / "manifest.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest file not found at {manifest_path}. Run tools/prepare_manifest.py first."
            )
        manifest_checksum = compute_manifest_checksum(manifest_path)
        print(f"[INFO] Manifest SHA-256: {manifest_checksum}")
        train_dataset = FaceSRDataset(
            images_root=images_root,
            manifest_path=manifest_path,
            split="train",
            train_degradation=train_deg,
            track_a_probability=track_a_prob,
            sparnet_hd_config=sparnet_cfg,
        )
        val_dataset = FaceSRDataset(
            images_root=images_root,
            manifest_path=manifest_path,
            split="val",
        )

    if len(train_dataset) == 0:
        raise ValueError("Training dataset has 0 samples. Training cannot proceed.")
    if len(val_dataset) == 0:
        raise ValueError("Validation dataset has 0 samples. Validation split must not be empty.")

    return train_dataset, val_dataset, manifest_checksum


def validate_checkpoint_file(
    checkpoint_path: str | Path,
    expected_manifest_checksum: Optional[str] = None,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Validate that a checkpoint file exists, is non-empty, and has all required states.

    Checks:
      1. File exists and is non-empty (>0 bytes).
      2. File unpickles cleanly via torch.load.
      3. Content is a dictionary.
      4. Contains required keys: 'step', 'model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict'.
      5. 'step' is a positive integer.
      6. 'scheduler_state_dict' has 'last_step' matching 'step'.
      7. If expected_manifest_checksum is provided and checkpoint has 'manifest_checksum', they match.

    Returns:
        (is_valid, checkpoint_dict_or_None, reason_str)
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        return False, None, f"File not found: {path}"
    if path.stat().st_size == 0:
        return False, None, f"File is empty (0 bytes): {path}"

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        return False, None, f"Unpickling failed ({e.__class__.__name__}: {e})"

    if not isinstance(ckpt, dict):
        return False, None, f"Expected dict, got {type(ckpt).__name__}"

    required_keys = ["step", "model_state_dict", "optimizer_state_dict", "scheduler_state_dict"]
    missing = [k for k in required_keys if k not in ckpt]
    if missing:
        return False, None, f"Missing required keys: {missing}"

    step = ckpt.get("step")
    if not isinstance(step, int) or step <= 0:
        return False, None, f"Invalid step: {step} (expected positive int)"

    model_sd = ckpt.get("model_state_dict")
    if not isinstance(model_sd, (dict, collections.abc.Mapping)) or len(model_sd) == 0:
        return False, None, "model_state_dict is empty or invalid"

    opt_sd = ckpt.get("optimizer_state_dict")
    if not isinstance(opt_sd, dict) or "param_groups" not in opt_sd:
        return False, None, "optimizer_state_dict missing param_groups"

    sched_sd = ckpt.get("scheduler_state_dict")
    if not isinstance(sched_sd, dict) or "last_step" not in sched_sd:
        return False, None, "scheduler_state_dict missing last_step"
    if sched_sd["last_step"] != step:
        return False, None, f"scheduler last_step ({sched_sd['last_step']}) != checkpoint step ({step})"

    if expected_manifest_checksum is not None:
        ckpt_checksum = ckpt.get("manifest_checksum")
        if not ckpt_checksum:
            return False, None, "Checkpoint is missing 'manifest_checksum'"
        if ckpt_checksum != expected_manifest_checksum:
            return (
                False,
                None,
                f"Manifest checksum mismatch: {ckpt_checksum} != {expected_manifest_checksum}",
            )

    return True, ckpt, "OK"


def find_latest_valid_checkpoint(
    search_dirs: Sequence[str | Path],
    expected_manifest_checksum: Optional[str] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Scan search_dirs in priority order for the latest valid checkpoint.

    Memory-optimized: keeps at most one loaded checkpoint dictionary in RAM at any time.
    Within each directory, candidates are evaluated in descending order of step:
      - 'last.pt' and periodic checkpoints 'checkpoint_step_<N>.pt'.
      - Candidates with higher step are tested before lower step.
      - If a candidate is corrupted or invalid, a warning is logged and the next
        highest candidate is tested.

    If no valid checkpoint is found in the current directory, falls back to the next directory
    in search_dirs.

    Returns:
        (valid_checkpoint_path, loaded_checkpoint_dict)

    Raises:
        FileNotFoundError: If no valid checkpoint is found across all search_dirs.
    """
    re_step = re.compile(r"^checkpoint_step_(\d+)\.pt$")
    errors_encountered: List[str] = []

    for s_dir in search_dirs:
        dir_path = Path(s_dir)
        if not dir_path.is_dir():
            continue

        periodic_entries: List[Tuple[int, Path]] = []
        for f in dir_path.iterdir():
            m = re_step.match(f.name)
            if m:
                periodic_entries.append((int(m.group(1)), f))

        periodic_entries.sort(key=lambda x: x[0], reverse=True)
        last_pt = dir_path / "last.pt"

        # Check last.pt first if it exists
        last_ckpt: Optional[Dict[str, Any]] = None
        last_step: Optional[int] = None
        if last_pt.is_file():
            is_valid, ckpt, reason = validate_checkpoint_file(
                last_pt, expected_manifest_checksum=expected_manifest_checksum
            )
            if is_valid and ckpt is not None:
                last_ckpt = ckpt
                last_step = ckpt["step"]
            else:
                warn_msg = f"[WARN] Checkpoint {last_pt} is invalid/corrupted ({reason}). Trying periodic checkpoints..."
                print(warn_msg)
                errors_encountered.append(f"{last_pt}: {reason}")

        # If last.pt is valid and no periodic file has a strictly higher step, last.pt is the latest!
        if last_ckpt is not None and last_step is not None:
            max_periodic_step = periodic_entries[0][0] if periodic_entries else -1
            if last_step >= max_periodic_step:
                print(f"[Checkpoint Discovery] Selected latest valid checkpoint: {last_pt} (step {last_step})")
                return last_pt, last_ckpt

            # If there are periodic files with step > last_step, test them descending
            higher_periodic = [p for p in periodic_entries if p[0] > last_step]
            for p_step, p_path in higher_periodic:
                is_valid, ckpt, reason = validate_checkpoint_file(
                    p_path, expected_manifest_checksum=expected_manifest_checksum
                )
                if is_valid and ckpt is not None:
                    # Found valid periodic checkpoint higher than last.pt
                    del last_ckpt  # Free memory
                    print(f"[Checkpoint Discovery] Selected latest valid checkpoint: {p_path} (step {p_step})")
                    return p_path, ckpt
                else:
                    warn_msg = f"[WARN] Checkpoint {p_path} is invalid/corrupted ({reason}). Trying next candidate..."
                    print(warn_msg)
                    errors_encountered.append(f"{p_path}: {reason}")

            # None of the higher periodic files were valid, so last.pt is our best valid candidate
            print(f"[Checkpoint Discovery] Selected latest valid checkpoint: {last_pt} (step {last_step})")
            return last_pt, last_ckpt

        # If last.pt was not present or corrupted, scan periodic files in descending order
        for p_step, p_path in periodic_entries:
            is_valid, ckpt, reason = validate_checkpoint_file(
                p_path, expected_manifest_checksum=expected_manifest_checksum
            )
            if is_valid and ckpt is not None:
                print(f"[Checkpoint Discovery] Selected latest valid checkpoint: {p_path} (step {p_step})")
                return p_path, ckpt
            else:
                warn_msg = f"[WARN] Checkpoint {p_path} is invalid/corrupted ({reason}). Trying next candidate..."
                print(warn_msg)
                errors_encountered.append(f"{p_path}: {reason}")

    raise FileNotFoundError(
        f"No valid checkpoint found in search dirs {list(search_dirs)}. Encountered issues: {errors_encountered}"
    )


def setup_amp(amp_mode: str, device: torch.device) -> Tuple[bool, torch.dtype, Optional[torch.amp.GradScaler]]:
    """Determine AMP configuration and GradScaler based on config and hardware capability."""
    if device.type != "cuda":
        return False, torch.float32, None

    if amp_mode == "bf16_auto":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, None
        else:
            # Fallback to fp16 with GradScaler
            scaler = torch.amp.GradScaler("cuda", enabled=True)
            return True, torch.float16, scaler
    elif amp_mode == "fp16":
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        return True, torch.float16, scaler
    elif amp_mode == "bf16":
        return True, torch.bfloat16, None
    return False, torch.float32, None


def train_steps(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    total_steps: int,
    device: torch.device,
    val_loader: Optional[DataLoader] = None,
    val_interval: int = 1000,
    checkpoint_interval: int = 1000,
    checkpoint_dir: Optional[Path] = None,
    config: Optional[Dict[str, Any]] = None,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
    scaler: Optional[torch.amp.GradScaler] = None,
    start_step: int = 0,
    initial_best_val_psnr: Optional[float] = None,
    initial_best_val_step: Optional[int] = None,
    manifest_checksum: Optional[str] = None,
    ema: Optional[ModelEMA] = None,
    scheduler: Optional[Any] = None,
    log_interval: Optional[int] = None,
    post_validation_callback: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    post_checkpoint_callback: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Execute step-based training loop with validation, EMA, and best checkpoint tracking."""
    model.to(device)
    model.train()

    if log_interval is None:
        log_interval = int((config or {}).get("train", {}).get("log_interval", 100))

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = checkpoint_dir / "train_metrics.jsonl"
        if start_step > 0:
            resume_record = {
                "event": "resume",
                "resumed_from_step": start_step,
                "best_val_psnr": round(float(initial_best_val_psnr), 4) if initial_best_val_psnr is not None else None,
                "best_val_step": initial_best_val_step,
                "timestamp": round(float(time.time()), 2),
            }
            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(resume_record) + "\n")

    start_time = time.time()
    step = start_step
    seed = config.get("seed", 42) if config else 42
    losses: list[float] = []
    data_iter = iter(train_loader)
    best_val_psnr = initial_best_val_psnr if initial_best_val_psnr is not None else float("-inf")
    best_val_step: Optional[int] = initial_best_val_step
    last_val_psnr: Optional[float] = None
    last_val_step: Optional[int] = None

    while step < total_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if amp_enabled:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                sr = model(lr)
                loss = criterion(sr, hr)
        else:
            sr = model(lr)
            loss = criterion(sr, hr)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        step += 1
        loss_val = loss.item()
        losses.append(loss_val)

        if scheduler is not None:
            scheduler.step()

        if ema is not None:
            ema.update(model)

        # Periodic training log
        if log_interval > 0 and (step % log_interval == 0 or step == total_steps):
            window = min(log_interval, len(losses))
            rolling_loss = sum(losses[-window:]) / window
            elapsed = time.time() - start_time
            steps_done = step - start_step
            steps_per_sec = round(float(steps_done / max(1e-6, elapsed)), 2)
            curr_lr = scheduler.get_lr_at_step(step) if scheduler is not None else optimizer.param_groups[0]["lr"]
            peak_gpu_mem = None
            if device.type == "cuda" and torch.cuda.is_available():
                peak_gpu_mem = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)

            gpu_str = f" - Peak GPU: {peak_gpu_mem:.1f} MB" if peak_gpu_mem is not None else ""
            print(
                f"Step [{step}/{total_steps}] - Loss: {rolling_loss:.5f} - "
                f"LR: {curr_lr:.8f} - {steps_per_sec:.1f} steps/s - "
                f"Elapsed: {elapsed:.1f}s{gpu_str}"
            )

            if checkpoint_dir is not None:
                jsonl_path = checkpoint_dir / "train_metrics.jsonl"
                train_record = {
                    "event": "train",
                    "step": step,
                    "train_loss": round(float(rolling_loss), 6),
                    "learning_rate": float(curr_lr),
                    "elapsed_train_seconds": round(float(elapsed), 2),
                    "steps_per_second": steps_per_sec,
                    "peak_gpu_memory_mb": peak_gpu_mem,
                }
                with open(jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(train_record) + "\n")

        # Validation: Aggregate per-image PSNR and SSIM across the val split (no augmentation)
        if val_loader is not None and (step % val_interval == 0 or step == total_steps):
            use_ema_val = bool(
                ema is not None
                and (config or {}).get("train", {}).get("ema", {}).get("use_for_validation", False)
            )
            val_weights_label = "ema" if use_ema_val else "raw"

            model.eval()
            if ema is not None:
                ema.ema_model.eval()

            raw_psnrs: list[float] = []
            raw_ssims: list[float] = []
            ema_psnrs: list[float] = []
            ema_ssims: list[float] = []

            with torch.no_grad():
                for v_batch in val_loader:
                    v_lr = v_batch["lr"].to(device, non_blocking=True)
                    v_hr = v_batch["hr"].to(device, non_blocking=True)

                    # 1. Raw model evaluation
                    v_sr_raw = model(v_lr)
                    _, per_img_p = calculate_psnr(v_sr_raw, v_hr, crop_border=4)
                    _, per_img_s = calculate_ssim(v_sr_raw, v_hr, crop_border=4)
                    raw_psnrs.extend(per_img_p)
                    raw_ssims.extend(per_img_s)

                    # 2. EMA model evaluation if present
                    if ema is not None:
                        v_sr_ema = ema.ema_model(v_lr)
                        _, per_img_ep = calculate_psnr(v_sr_ema, v_hr, crop_border=4)
                        _, per_img_es = calculate_ssim(v_sr_ema, v_hr, crop_border=4)
                        ema_psnrs.extend(per_img_ep)
                        ema_ssims.extend(per_img_es)

            if len(raw_psnrs) == 0:
                raise ValueError(
                    f"Validation loader at step {step} produced 0 samples! "
                    "Validation split must not be empty."
                )

            avg_raw_psnr = sum(raw_psnrs) / len(raw_psnrs)
            avg_raw_ssim = sum(raw_ssims) / len(raw_ssims)
            avg_ema_psnr = (sum(ema_psnrs) / len(ema_psnrs)) if ema is not None else None
            avg_ema_ssim = (sum(ema_ssims) / len(ema_ssims)) if ema is not None else None

            avg_val_psnr = avg_ema_psnr if (use_ema_val and avg_ema_psnr is not None) else avg_raw_psnr
            last_val_psnr = avg_val_psnr
            last_val_step = step
            best_display = f"{best_val_psnr:.2f} dB" if best_val_psnr != float("-inf") else "None"

            if ema is not None and avg_ema_psnr is not None:
                print(
                    f"Step [{step}/{total_steps}] - Train Loss: {loss_val:.5f} - "
                    f"Val PSNR: Raw={avg_raw_psnr:.2f} dB, EMA={avg_ema_psnr:.2f} dB | "
                    f"Val SSIM: Raw={avg_raw_ssim:.4f}, EMA={avg_ema_ssim:.4f} "
                    f"(best {val_weights_label} PSNR so far: {best_display})"
                )
            else:
                print(
                    f"Step [{step}/{total_steps}] - Train Loss: {loss_val:.5f} - "
                    f"Val PSNR ({val_weights_label}): {avg_val_psnr:.2f} dB | "
                    f"Val SSIM: {avg_raw_ssim:.4f} (best so far: {best_display})"
                )

            # Check and save best checkpoint based on validation PSNR
            if avg_val_psnr > best_val_psnr:
                best_val_psnr = avg_val_psnr
                best_val_step = step
                if checkpoint_dir is not None:
                    best_ckpt_path = checkpoint_dir / "best.pt"
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        step=step,
                        config=config or {},
                        save_path=best_ckpt_path,
                        val_psnr=avg_val_psnr,
                        val_step=step,
                        best_val_psnr=best_val_psnr,
                        best_val_step=best_val_step,
                        last_val_psnr=last_val_psnr,
                        last_val_step=last_val_step,
                        seed=seed,
                        manifest_checksum=manifest_checksum,
                        scaler=scaler,
                        train_time_seconds=time.time() - start_time,
                        ema=ema,
                        scheduler=scheduler,
                    )
                    print(f"--> Saved new best checkpoint to {best_ckpt_path} (Val PSNR: {best_val_psnr:.2f} dB)")
                    if post_checkpoint_callback is not None:
                        post_checkpoint_callback(step, str(best_ckpt_path))

            # Record metrics to JSONL structured log
            if checkpoint_dir is not None:
                jsonl_path = checkpoint_dir / "train_metrics.jsonl"
                peak_gpu_mem = None
                if device.type == "cuda" and torch.cuda.is_available():
                    peak_gpu_mem = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
                curr_lr = scheduler.get_lr_at_step(step) if scheduler is not None else optimizer.param_groups[0]["lr"]
                log_record = {
                    "event": "validation",
                    "step": step,
                    "train_loss": round(float(loss_val), 6),
                    "learning_rate": float(curr_lr),
                    "val_psnr": round(float(avg_val_psnr), 4),
                    "val_psnr_raw": round(float(avg_raw_psnr), 4),
                    "val_ssim_raw": round(float(avg_raw_ssim), 4),
                    "val_psnr_ema": round(float(avg_ema_psnr), 4) if avg_ema_psnr is not None else None,
                    "val_ssim_ema": round(float(avg_ema_ssim), 4) if avg_ema_ssim is not None else None,
                    "best_val_psnr": round(float(best_val_psnr), 4),
                    "best_val_step": best_val_step,
                    "validation_weights": val_weights_label,
                    "elapsed_train_seconds": round(float(time.time() - start_time), 2),
                    "peak_gpu_memory_mb": peak_gpu_mem,
                }
                with open(jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(log_record) + "\n")

                if post_validation_callback is not None:
                    post_validation_callback(step, log_record)

            model.train()

        # Periodic checkpointing
        if checkpoint_dir is not None and (step % checkpoint_interval == 0 or step == total_steps):
            ckpt_path = checkpoint_dir / f"checkpoint_step_{step}.pt"
            is_val_step = (last_val_step == step)
            step_val_psnr = last_val_psnr if is_val_step else None
            step_val_step = last_val_step if is_val_step else None
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=step,
                config=config or {},
                save_path=ckpt_path,
                val_psnr=step_val_psnr,
                val_step=step_val_step,
                best_val_psnr=best_val_psnr if best_val_psnr != float("-inf") else None,
                best_val_step=best_val_step,
                last_val_psnr=last_val_psnr,
                last_val_step=last_val_step,
                seed=seed,
                manifest_checksum=manifest_checksum,
                scaler=scaler,
                train_time_seconds=time.time() - start_time,
                ema=ema,
                scheduler=scheduler,
            )
            # Synchronize last.pt with latest periodic checkpoint
            last_periodic_path = checkpoint_dir / "last.pt"
            try:
                shutil.copy2(ckpt_path, last_periodic_path)
            except Exception as e:
                print(f"[WARN] Failed to synchronize {ckpt_path} to {last_periodic_path}: {e}")
            if post_checkpoint_callback is not None:
                post_checkpoint_callback(step, str(ckpt_path))

    # Save final checkpoint as last.pt
    if checkpoint_dir is not None:
        last_ckpt_path = checkpoint_dir / "last.pt"
        is_val_step = (last_val_step == step)
        step_val_psnr = last_val_psnr if is_val_step else None
        step_val_step = last_val_step if is_val_step else None
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            step=step,
            config=config or {},
            save_path=last_ckpt_path,
            val_psnr=step_val_psnr,
            val_step=step_val_step,
            best_val_psnr=best_val_psnr if best_val_psnr != float("-inf") else None,
            best_val_step=best_val_step,
            last_val_psnr=last_val_psnr,
            last_val_step=last_val_step,
            seed=seed,
            manifest_checksum=manifest_checksum,
            scaler=scaler,
            train_time_seconds=time.time() - start_time,
            ema=ema,
            scheduler=scheduler,
        )
        print(f"--> Saved final checkpoint to {last_ckpt_path}")
        if post_checkpoint_callback is not None:
            post_checkpoint_callback(step, str(last_ckpt_path))

    total_time = time.time() - start_time
    print(f"--> Total training time: {total_time:.2f} s")
    return {
        "final_step": step,
        "losses": losses,
        "initial_loss": sum(losses[:min(5, len(losses))]) / min(5, len(losses)) if losses else 0.0,
        "final_loss": sum(losses[-min(5, len(losses)):]) / min(5, len(losses)) if losses else 0.0,
        "best_val_psnr": best_val_psnr if best_val_psnr != float("-inf") else None,
        "best_val_step": best_val_step,
        "train_time_seconds": round(total_time, 2),
    }


def seed_worker(worker_id: int) -> None:
    """Deterministic worker initialization function for reproducible data augmentation."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)


def main():
    parser = argparse.ArgumentParser(description="Train Face SR model")
    parser.add_argument("--config", type=str, default="configs/residual_small.yaml")
    parser.add_argument("--checkpoint-dir", type=str, default="runs/train")
    parser.add_argument("--synthetic", action="store_true", help="Explicitly enable synthetic fixtures mode")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--init-ema", type=str, default=None, help="Start a fresh run from EMA weights in this checkpoint")
    parser.add_argument("--steps", type=int, default=None, help="Override training steps count")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--val-interval", type=int, default=None, help="Override validation interval")
    parser.add_argument("--checkpoint-interval", type=int, default=None, help="Override checkpoint interval")
    parser.add_argument("--log-interval", type=int, default=None, help="Override log interval")
    args = parser.parse_args()
    if args.resume and args.init_ema:
        parser.error("--resume and --init-ema cannot be used together")

    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.val_interval is not None:
        cfg["train"]["val_interval"] = args.val_interval
    if args.checkpoint_interval is not None:
        cfg["train"]["checkpoint_interval"] = args.checkpoint_interval
    if args.log_interval is not None:
        cfg["train"]["log_interval"] = args.log_interval

    validate_config(cfg)
    seed = cfg.get("seed", 42)
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(cfg).to(device)
    if args.init_ema:
        apply_ema_initialization(model, cfg, args.init_ema)

    optimizer = build_optimizer(model, cfg["train"])
    scheduler = build_scheduler(optimizer, cfg["train"])
    ema_cfg = cfg["train"].get("ema", {})
    ema = ModelEMA(model, decay=float(ema_cfg.get("decay", 0.999)), device=device) if ema_cfg.get("enabled", False) else None
    criterion = L1Loss()
    amp_enabled, amp_dtype, scaler = setup_amp(cfg["train"].get("amp", "bf16_auto"), device)

    start_step = 0
    resumed_best_val_psnr = None
    resumed_best_val_step = None
    if args.resume:
        start_step, resumed_best_val_psnr, resumed_best_val_step = resume_training_checkpoint(
            checkpoint_path=args.resume,
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            scaler=scaler,
            ema=ema,
            scheduler=scheduler,
        )

    train_dataset, val_dataset, manifest_checksum = build_train_val_datasets(
        cfg=cfg,
        synthetic=args.synthetic,
    )

    batch_size = cfg["train"]["batch_size"]
    num_workers = int(cfg["train"].get("num_workers", 0))
    pin_memory = bool(cfg["train"].get("pin_memory", True) and device.type == "cuda")
    persistent_workers = bool(cfg["train"].get("persistent_workers", False) and num_workers > 0)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=max(1, min(batch_size, len(train_dataset))),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        generator=loader_generator,
        worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(1, min(batch_size, len(val_dataset))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    print(f"Train samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=cfg["train"]["steps"],
        device=device,
        val_loader=val_loader,
        val_interval=cfg["train"]["val_interval"],
        checkpoint_interval=cfg["train"]["checkpoint_interval"],
        checkpoint_dir=Path(args.checkpoint_dir),
        config=cfg,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        scaler=scaler,
        start_step=start_step,
        initial_best_val_psnr=resumed_best_val_psnr,
        initial_best_val_step=resumed_best_val_step,
        manifest_checksum=manifest_checksum,
        ema=ema,
        scheduler=scheduler,
        log_interval=cfg["train"].get("log_interval", 100),
    )


if __name__ == "__main__":
    main()
