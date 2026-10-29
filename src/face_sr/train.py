"""Training pipeline and checkpointing for Face Super-Resolution."""

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from face_sr.config import load_config, validate_config
from face_sr.data.dataset import FaceSRDataset
from face_sr.losses import L1Loss
from face_sr.metrics import calculate_psnr
from face_sr.models.registry import build_model
from face_sr.seed import get_environment_report, get_git_commit_hash, seed_everything


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: Dict[str, Any],
    save_path: str | Path,
    seed: int = 42,
    manifest_checksum: Optional[str] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> None:
    """Save model, optimizer, step, config, commit, and environment metadata."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "seed": seed,
        "git_commit": get_git_commit_hash(),
        "manifest_checksum": manifest_checksum,
        "environment": get_environment_report(),
    }
    if scaler is not None and scaler.is_enabled():
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    torch.save(checkpoint, save_path)


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Dict[str, Any]:
    """Load checkpoint weights and optionally restore optimizer and scaler states."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scaler is not None and "scaler_state_dict" in checkpoint and scaler.is_enabled():
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint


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
) -> Dict[str, Any]:
    """Execute step-based training loop."""
    model.to(device)
    model.train()

    step = start_step
    losses: list[float] = []
    data_iter = iter(train_loader)

    while step < total_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)

        optimizer.zero_grad()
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

        # Validation: Aggregate per-image PSNR to avoid batch size weighting artifacts
        if val_loader is not None and (step % val_interval == 0 or step == total_steps):
            model.eval()
            all_per_image_psnrs: list[float] = []
            with torch.no_grad():
                for v_batch in val_loader:
                    v_lr = v_batch["lr"].to(device)
                    v_hr = v_batch["hr"].to(device)
                    v_sr = model(v_lr)
                    _, per_img = calculate_psnr(v_sr, v_hr, crop_border=4)
                    all_per_image_psnrs.extend(per_img)
            avg_val_psnr = sum(all_per_image_psnrs) / len(all_per_image_psnrs) if all_per_image_psnrs else 0.0
            print(f"Step [{step}/{total_steps}] - Train Loss: {loss_val:.5f} - Val PSNR: {avg_val_psnr:.2f} dB")
            model.train()

        # Checkpointing
        if checkpoint_dir is not None and (step % checkpoint_interval == 0 or step == total_steps):
            ckpt_path = checkpoint_dir / f"checkpoint_step_{step}.pt"
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=step,
                config=config or {},
                save_path=ckpt_path,
                scaler=scaler,
            )

    return {
        "final_step": step,
        "losses": losses,
        "initial_loss": sum(losses[:min(5, len(losses))]) / min(5, len(losses)),
        "final_loss": sum(losses[-min(5, len(losses)):]) / min(5, len(losses)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Face SR model")
    parser.add_argument("--config", type=str, default="configs/residual_small.yaml")
    parser.add_argument("--checkpoint-dir", type=str, default="runs/train")
    parser.add_argument("--synthetic", action="store_true", help="Explicitly enable synthetic fixtures mode")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    args = parser.parse_args()

    cfg = load_config(args.config)
    validate_config(cfg)
    seed_everything(cfg.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    criterion = L1Loss()
    amp_enabled, amp_dtype, scaler = setup_amp(cfg["train"].get("amp", "bf16_auto"), device)

    start_step = 0
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        ckpt = load_checkpoint(args.resume, model=model, optimizer=optimizer, scaler=scaler)
        start_step = ckpt.get("step", 0)
        print(f"Restored model and optimizer at step {start_step}")

    if args.synthetic:
        print("[INFO] Synthetic fixture mode explicitly enabled.")
        train_dataset = FaceSRDataset(
            synthetic=True,
            synthetic_num_images=8,
            split="train",
        )
    else:
        images_root = cfg["data"].get("images_root")
        if not images_root or not Path(images_root).is_dir():
            raise ValueError(
                f"Missing or invalid data.images_root: '{images_root}'. "
                "Specify a valid images_root in the config or pass --synthetic for test fixture mode."
            )
        manifest_path = Path(cfg["data"]["manifests_root"]) / "manifest.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest file not found at {manifest_path}. Run tools/prepare_manifest.py first."
            )
        train_dataset = FaceSRDataset(
            images_root=images_root,
            manifest_path=manifest_path,
            split="train",
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=min(cfg["train"]["batch_size"], len(train_dataset)),
        shuffle=True,
    )

    train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=cfg["train"]["steps"],
        device=device,
        checkpoint_dir=Path(args.checkpoint_dir),
        config=cfg,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        scaler=scaler,
        start_step=start_step,
    )


if __name__ == "__main__":
    main()
