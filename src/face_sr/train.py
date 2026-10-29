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
    torch.save(checkpoint, save_path)


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, Any]:
    """Load checkpoint weights and optionally restore optimizer state."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def setup_amp(amp_mode: str, device: torch.device) -> Tuple[bool, torch.dtype]:
    """Determine AMP configuration based on config and device capability."""
    if device.type != "cuda":
        return False, torch.float32

    if amp_mode == "bf16_auto":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        else:
            return True, torch.float16
    elif amp_mode == "fp16":
        return True, torch.float16
    elif amp_mode == "bf16":
        return True, torch.bfloat16
    return False, torch.float32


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

        loss.backward()
        optimizer.step()

        step += 1
        loss_val = loss.item()
        losses.append(loss_val)

        # Validation
        if val_loader is not None and (step % val_interval == 0 or step == total_steps):
            model.eval()
            val_psnrs = []
            with torch.no_grad():
                for v_batch in val_loader:
                    v_lr = v_batch["lr"].to(device)
                    v_hr = v_batch["hr"].to(device)
                    v_sr = model(v_lr)
                    mean_p, _ = calculate_psnr(v_sr, v_hr, crop_border=4)
                    val_psnrs.append(mean_p)
            avg_val_psnr = sum(val_psnrs) / len(val_psnrs) if val_psnrs else 0.0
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
    parser.add_argument("--synthetic", action="store_true", help="Train on synthetic fixtures")
    args = parser.parse_args()

    cfg = load_config(args.config)
    validate_config(cfg)
    seed_everything(cfg.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    criterion = L1Loss()

    use_synthetic = args.synthetic or (cfg["data"]["images_root"] is None)
    train_dataset = FaceSRDataset(
        images_root=cfg["data"]["images_root"],
        manifest_path=Path(cfg["data"]["manifests_root"]) / "manifest.csv" if not use_synthetic else None,
        split="train",
        synthetic=use_synthetic,
        synthetic_num_images=8,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(cfg["train"]["batch_size"], len(train_dataset)),
        shuffle=True,
    )

    amp_enabled, amp_dtype = setup_amp(cfg["train"].get("amp", "bf16_auto"), device)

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
    )


if __name__ == "__main__":
    main()
