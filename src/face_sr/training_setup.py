"""Reusable setup helpers for training entry points and cloud runners."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any, Optional

import torch
import torch.nn as nn

from face_sr.checkpoints import initialize_from_ema_checkpoint, load_checkpoint
from face_sr.data.dataset import FaceSRDataset
from face_sr.data.manifest import compute_manifest_checksum


def apply_ema_initialization(
    model: nn.Module,
    cfg: dict[str, Any],
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Initialize a new run from EMA weights and record source provenance."""
    source = initialize_from_ema_checkpoint(model, checkpoint_path)
    cfg["train"]["initialization"] = {"weights": "ema", **source}
    print(
        f"[Init-EMA] Initialized model strictly from EMA at step {source['source_step']} "
        f"(SHA-256: {source['sha256']})"
    )
    return source


def resume_training_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: dict[str, Any],
    scaler: Optional[torch.amp.GradScaler] = None,
    ema: Optional[Any] = None,
    scheduler: Optional[Any] = None,
) -> tuple[int, Optional[float], Optional[int]]:
    """Resume a run and preserve optimizer, schedule, EMA, and provenance."""
    print(f"Resuming from checkpoint: {checkpoint_path}")
    checkpoint = load_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        ema=ema,
        scheduler=scheduler,
    )

    if cfg["data"].get("train_degradation") == "sparnet_hd":
        previous_config = checkpoint.get("config") or {}
        previous_mode = previous_config.get("data", {}).get("train_degradation", "track_a")
        if previous_mode != "sparnet_hd":
            raise ValueError("Cannot resume a Track A checkpoint as SPARNetHD-style fine-tuning; use --init-ema")

    previous_initialization = (checkpoint.get("config") or {}).get("train", {}).get("initialization")
    if previous_initialization is not None:
        cfg["train"]["initialization"] = previous_initialization

    start_step = checkpoint.get("step", 0)
    best_psnr = checkpoint.get("best_val_psnr")
    best_step = checkpoint.get("best_val_step")
    print(f"Restored model and optimizer at step {start_step} (Resumed Best Val PSNR: {best_psnr})")
    return start_step, best_psnr, best_step


def build_train_val_datasets(
    cfg: dict[str, Any],
    synthetic: bool = False,
) -> tuple[FaceSRDataset, FaceSRDataset, Optional[str]]:
    """Build train/validation datasets; validation always uses clean Track A."""
    data_config = cfg["data"]
    train_degradation = data_config.get("train_degradation", "track_a")
    track_a_probability = float(data_config.get("track_a_probability", 0.2))
    sparnet_config = data_config.get("sparnet_hd")

    if synthetic:
        print("[INFO] Synthetic fixture mode explicitly enabled.")
        train_dataset = FaceSRDataset(
            synthetic=True,
            synthetic_num_images=8,
            synthetic_split=True,
            split="train",
            train_degradation=train_degradation,
            track_a_probability=track_a_probability,
            sparnet_hd_config=sparnet_config,
        )
        val_dataset = FaceSRDataset(
            synthetic=True,
            synthetic_num_images=8,
            synthetic_split=True,
            split="val",
        )
        manifest_checksum = None
    else:
        images_root = data_config.get("images_root")
        if not images_root or not Path(images_root).is_dir():
            raise ValueError(
                f"Missing or invalid data.images_root: '{images_root}'. "
                "Specify a valid images_root in the config or pass --synthetic for test fixture mode."
            )
        manifest_path = Path(data_config["manifests_root"]) / "manifest.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest file not found at {manifest_path}. Run tools/prepare_manifest.py first.")

        manifest_checksum = compute_manifest_checksum(manifest_path)
        print(f"[INFO] Manifest SHA-256: {manifest_checksum}")
        train_dataset = FaceSRDataset(
            images_root=images_root,
            manifest_path=manifest_path,
            split="train",
            train_degradation=train_degradation,
            track_a_probability=track_a_probability,
            sparnet_hd_config=sparnet_config,
        )
        val_dataset = FaceSRDataset(images_root=images_root, manifest_path=manifest_path, split="val")

    if len(train_dataset) == 0:
        raise ValueError("Training dataset has 0 samples. Training cannot proceed.")
    if len(val_dataset) == 0:
        raise ValueError("Validation dataset has 0 samples. Validation split must not be empty.")
    return train_dataset, val_dataset, manifest_checksum


def setup_amp(
    amp_mode: str,
    device: torch.device,
) -> tuple[bool, torch.dtype, Optional[torch.amp.GradScaler]]:
    """Resolve autocast dtype and gradient scaling for the selected device."""
    if device.type != "cuda":
        return False, torch.float32, None
    if amp_mode == "bf16_auto":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, None
        return True, torch.float16, torch.amp.GradScaler("cuda", enabled=True)
    if amp_mode == "fp16":
        return True, torch.float16, torch.amp.GradScaler("cuda", enabled=True)
    if amp_mode == "bf16":
        return True, torch.bfloat16, None
    return False, torch.float32, None


def seed_worker(worker_id: int) -> None:
    """Seed Python RNG in each DataLoader worker from PyTorch's worker seed."""
    del worker_id  # The seed is already encoded in torch.initial_seed().
    random.seed(torch.initial_seed() % (2**32))
