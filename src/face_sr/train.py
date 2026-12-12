"""Step-based training engine and command-line entry point for Face-SR.

Checkpoint I/O and run setup live in dedicated modules.  The imports below are
kept public for backward compatibility with existing tools that import these
helpers from :mod:`face_sr.train`.
"""

import argparse
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from face_sr.checkpoints import (
    copy_checkpoint,
    find_latest_valid_checkpoint,
    initialize_from_ema_checkpoint,
    load_checkpoint,
    save_checkpoint,
    validate_checkpoint_file,
)
from face_sr.config import load_config, validate_config
from face_sr.ema import ModelEMA
from face_sr.losses import L1Loss
from face_sr.metrics import calculate_psnr_ssim
from face_sr.models.registry import build_model
from face_sr.optim import build_optimizer, build_scheduler
from face_sr.seed import seed_everything
from face_sr.training_setup import (
    apply_ema_initialization,
    build_train_val_datasets,
    resume_training_checkpoint,
    seed_worker,
    setup_amp,
)


def _append_metrics(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def _peak_gpu_memory_mb(device: torch.device) -> float | None:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    return None


@torch.no_grad()
def _validate(
    models: list[nn.Module], loader: DataLoader, device: torch.device, step: int
) -> list[tuple[float, float]]:
    psnr = [[] for _ in models]
    ssim = [[] for _ in models]
    for batch in loader:
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        for index, model in enumerate(models):
            (_, per_image_psnr), (_, per_image_ssim) = calculate_psnr_ssim(model(lr), hr, crop_border=4)
            psnr[index].extend(per_image_psnr)
            ssim[index].extend(per_image_ssim)

    if not psnr[0]:
        raise ValueError(
            f"Validation loader at step {step} produced 0 samples! Validation split must not be empty."
        )
    return [(sum(p) / len(p), sum(s) / len(s)) for p, s in zip(psnr, ssim)]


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

    config = config or {}
    train_config = config.get("train", {})
    if log_interval is None:
        log_interval = int(train_config.get("log_interval", 100))
    use_ema_val = ema is not None and train_config.get("ema", {}).get("use_for_validation", False)
    val_weights_label = "ema" if use_ema_val else "raw"

    jsonl_path = None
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
            _append_metrics(jsonl_path, resume_record)

    start_time = time.time()
    step = start_step
    seed = config.get("seed", 42)
    losses: list[float] = []
    data_iter = iter(train_loader)
    best_val_psnr = initial_best_val_psnr if initial_best_val_psnr is not None else float("-inf")
    best_val_step: Optional[int] = initial_best_val_step
    last_val_psnr: Optional[float] = None
    last_val_step: Optional[int] = None
    last_written_step: Optional[int] = None

    def write_checkpoint(path: Path) -> None:
        at_validation_step = last_val_step == step
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            step=step,
            config=config,
            save_path=path,
            val_psnr=last_val_psnr if at_validation_step else None,
            val_step=last_val_step if at_validation_step else None,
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
            peak_gpu_mem = _peak_gpu_memory_mb(device)

            gpu_str = f" - Peak GPU: {peak_gpu_mem:.1f} MB" if peak_gpu_mem is not None else ""
            print(
                f"Step [{step}/{total_steps}] - Loss: {rolling_loss:.5f} - "
                f"LR: {curr_lr:.8f} - {steps_per_sec:.1f} steps/s - "
                f"Elapsed: {elapsed:.1f}s{gpu_str}"
            )

            if jsonl_path is not None:
                train_record = {
                    "event": "train",
                    "step": step,
                    "train_loss": round(float(rolling_loss), 6),
                    "learning_rate": float(curr_lr),
                    "elapsed_train_seconds": round(float(elapsed), 2),
                    "steps_per_second": steps_per_sec,
                    "peak_gpu_memory_mb": peak_gpu_mem,
                }
                _append_metrics(jsonl_path, train_record)

        # Validation: Aggregate per-image PSNR and SSIM across the val split (no augmentation)
        if val_loader is not None and (step % val_interval == 0 or step == total_steps):
            validation_models = [model.eval()]
            if ema is not None:
                validation_models.append(ema.ema_model.eval())
            scores = _validate(validation_models, val_loader, device, step)
            avg_raw_psnr, avg_raw_ssim = scores[0]
            avg_ema_psnr, avg_ema_ssim = scores[1] if ema is not None else (None, None)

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
                    write_checkpoint(best_ckpt_path)
                    print(f"--> Saved new best checkpoint to {best_ckpt_path} (Val PSNR: {best_val_psnr:.2f} dB)")
                    if post_checkpoint_callback is not None:
                        post_checkpoint_callback(step, str(best_ckpt_path))

            # Record metrics to JSONL structured log
            if jsonl_path is not None:
                peak_gpu_mem = _peak_gpu_memory_mb(device)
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
                _append_metrics(jsonl_path, log_record)

                if post_validation_callback is not None:
                    post_validation_callback(step, log_record)

            model.train()

        # Periodic checkpointing
        if checkpoint_dir is not None and (step % checkpoint_interval == 0 or step == total_steps):
            ckpt_path = checkpoint_dir / f"checkpoint_step_{step}.pt"
            write_checkpoint(ckpt_path)
            try:
                copy_checkpoint(ckpt_path, checkpoint_dir / "last.pt")
                last_written_step = step
            except OSError as error:
                print(f"[WARN] Failed to synchronize {ckpt_path} to last.pt: {error}")
            if post_checkpoint_callback is not None:
                post_checkpoint_callback(step, str(ckpt_path))

    if checkpoint_dir is not None:
        last_ckpt_path = checkpoint_dir / "last.pt"
        # The final periodic checkpoint already contains the complete state.
        if last_written_step != step:
            write_checkpoint(last_ckpt_path)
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
