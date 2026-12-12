"""Checkpoint persistence, validation, and discovery utilities.

This module contains no training-loop code.  Keeping checkpoint I/O here makes
the resume contract explicit and lets command-line runners reuse it without
importing the full training entry point.
"""

from __future__ import annotations

import collections.abc
import hashlib
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from face_sr.seed import get_environment_report, get_git_commit_hash


def _publish_file(path: Path, write: Callable[[Path], object]) -> None:
    """Publish a complete file in one rename, keeping the previous file on failure."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def copy_checkpoint(source: Path, destination: Path) -> None:
    """Publish an independent copy without deserializing or overwriting in place."""
    _publish_file(destination, lambda temporary: shutil.copy2(source, temporary))


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def select_checkpoint_weights(checkpoint: dict, weights_mode: str = "auto") -> tuple[dict, str]:
    """Choose raw or EMA weights. Auto prefers EMA when available."""
    mode = weights_mode.lower()
    if mode not in ("auto", "ema", "raw"):
        raise ValueError(f"Invalid weights mode: '{weights_mode}'. Must be one of ['auto', 'ema', 'raw'].")
    ema_state = checkpoint.get("ema_state_dict")
    if mode != "raw" and ema_state is not None:
        return ema_state, "ema"
    if mode == "ema":
        raise ValueError("Requested --weights ema, but checkpoint does not contain 'ema_state_dict'.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint does not contain 'model_state_dict'.")
    return checkpoint["model_state_dict"], "raw"


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: Mapping[str, Any],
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
    """Persist training state and provenance needed for a safe resume."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint: dict[str, Any] = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_psnr": val_psnr,
        "val_step": val_step,
        "best_val_psnr": best_val_psnr,
        "best_val_step": best_val_step,
        "last_val_psnr": last_val_psnr,
        "last_val_step": last_val_step,
        "config": dict(config),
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

    def write(temporary: Path) -> None:
        with temporary.open("wb") as stream:
            torch.save(checkpoint, stream)

    _publish_file(path, write)


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    ema: Optional[Any] = None,
    scheduler: Optional[Any] = None,
) -> dict[str, Any]:
    """Load model weights and optionally restore all train-time state."""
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
        if checkpoint.get("ema_state_dict") is not None:
            ema.load_state_dict(checkpoint["ema_state_dict"])
            print("[INFO] Restored EMA state from checkpoint.")
        else:
            print("[WARN] No ema_state_dict found; initializing EMA from the restored online model.")
            if hasattr(ema, "ema_model"):
                ema.ema_model.load_state_dict(model.state_dict())

    if scheduler is not None:
        if checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print("[INFO] Restored scheduler state from checkpoint.")
        else:
            print("[WARN] No scheduler_state_dict found; keeping the current scheduler state.")

    return checkpoint


def initialize_from_ema_checkpoint(model: nn.Module, checkpoint_path: str | Path) -> dict[str, Any]:
    """Start a new run from strict EMA weights, without restoring optimizer state."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"EMA initialization checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("ema_state_dict")
    if state is None:
        raise ValueError(f"Checkpoint has no ema_state_dict: {path}")
    model.load_state_dict(state, strict=True)

    return {"path": str(path), "sha256": sha256_file(path), "source_step": checkpoint.get("step")}


def validate_checkpoint_file(
    checkpoint_path: str | Path,
    expected_manifest_checksum: Optional[str] = None,
) -> tuple[bool, Optional[dict[str, Any]], str]:
    """Validate a resumable checkpoint and return a human-readable reason."""
    path = Path(checkpoint_path)
    if not path.is_file():
        return False, None, f"File not found: {path}"
    if path.stat().st_size == 0:
        return False, None, f"File is empty (0 bytes): {path}"

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        return False, None, f"Unpickling failed ({error.__class__.__name__}: {error})"

    if not isinstance(checkpoint, dict):
        return False, None, f"Expected dict, got {type(checkpoint).__name__}"

    required = ("step", "model_state_dict", "optimizer_state_dict", "scheduler_state_dict")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        return False, None, f"Missing required keys: {missing}"

    step = checkpoint.get("step")
    if not isinstance(step, int) or step <= 0:
        return False, None, f"Invalid step: {step} (expected positive int)"

    model_state = checkpoint.get("model_state_dict")
    if not isinstance(model_state, collections.abc.Mapping) or not model_state:
        return False, None, "model_state_dict is empty or invalid"

    optimizer_state = checkpoint.get("optimizer_state_dict")
    if not isinstance(optimizer_state, dict) or "param_groups" not in optimizer_state:
        return False, None, "optimizer_state_dict missing param_groups"

    scheduler_state = checkpoint.get("scheduler_state_dict")
    if not isinstance(scheduler_state, dict) or "last_step" not in scheduler_state:
        return False, None, "scheduler_state_dict missing last_step"
    if scheduler_state["last_step"] != step:
        return False, None, f"scheduler last_step ({scheduler_state['last_step']}) != checkpoint step ({step})"

    if expected_manifest_checksum is not None:
        actual_checksum = checkpoint.get("manifest_checksum")
        if not actual_checksum:
            return False, None, "Checkpoint is missing 'manifest_checksum'"
        if actual_checksum != expected_manifest_checksum:
            return False, None, f"Manifest checksum mismatch: {actual_checksum} != {expected_manifest_checksum}"

    return True, checkpoint, "OK"


def find_latest_valid_checkpoint(
    search_dirs: Sequence[str | Path],
    expected_manifest_checksum: Optional[str] = None,
) -> tuple[Path, dict[str, Any]]:
    """Find the highest-step valid checkpoint, respecting directory priority."""
    step_pattern = re.compile(r"^checkpoint_step_(\d+)\.pt$")
    errors: list[str] = []

    for search_dir in search_dirs:
        directory = Path(search_dir)
        if not directory.is_dir():
            continue

        periodic: list[tuple[int, Path]] = []
        for path in directory.iterdir():
            match = step_pattern.match(path.name)
            if match:
                periodic.append((int(match.group(1)), path))
        periodic.sort(key=lambda item: item[0], reverse=True)

        last_path = directory / "last.pt"
        last_checkpoint: Optional[dict[str, Any]] = None
        last_step: Optional[int] = None
        if last_path.is_file():
            valid, checkpoint, reason = validate_checkpoint_file(last_path, expected_manifest_checksum)
            if valid and checkpoint is not None:
                last_checkpoint = checkpoint
                last_step = checkpoint["step"]
            else:
                _warn_invalid(last_path, reason, errors)

        if last_checkpoint is not None and last_step is not None:
            maximum_periodic_step = periodic[0][0] if periodic else -1
            if last_step >= maximum_periodic_step:
                return _selected(last_path, last_checkpoint)

            for periodic_step, periodic_path in periodic:
                if periodic_step <= last_step:
                    break
                valid, checkpoint, reason = validate_checkpoint_file(periodic_path, expected_manifest_checksum)
                if valid and checkpoint is not None:
                    del last_checkpoint
                    return _selected(periodic_path, checkpoint)
                _warn_invalid(periodic_path, reason, errors)
            return _selected(last_path, last_checkpoint)

        for _, periodic_path in periodic:
            valid, checkpoint, reason = validate_checkpoint_file(periodic_path, expected_manifest_checksum)
            if valid and checkpoint is not None:
                return _selected(periodic_path, checkpoint)
            _warn_invalid(periodic_path, reason, errors)

    raise FileNotFoundError(
        f"No valid checkpoint found in search dirs {list(search_dirs)}. Encountered issues: {errors}"
    )


def _selected(path: Path, checkpoint: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    print(f"[Checkpoint Discovery] Selected latest valid checkpoint: {path} (step {checkpoint['step']})")
    return path, checkpoint


def _warn_invalid(path: Path, reason: str, errors: list[str]) -> None:
    print(f"[WARN] Checkpoint {path} is invalid/corrupted ({reason}). Trying next candidate...")
    errors.append(f"{path}: {reason}")

