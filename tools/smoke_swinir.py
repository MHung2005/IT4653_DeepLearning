"""Synthetic smoke test for FaceSwinIR.

Runs a fast 10-step training loop on deterministic synthetic fixtures
to verify end-to-end pipeline compatibility (forward, backward, optimizer step,
checkpoint saving, and strict reloading) without touching real datasets or test splits.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict
import torch
from torch.utils.data import DataLoader

from face_sr.config import load_config
from face_sr.data.dataset import FaceSRDataset
from face_sr.data.degrade import bicubic_upsample
from face_sr.losses import L1Loss
from face_sr.metrics import calculate_psnr
from face_sr.models.registry import build_model, count_trainable_parameters
from face_sr.seed import seed_everything
from face_sr.train import load_checkpoint, save_checkpoint, setup_amp, train_steps


def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic smoke test for FaceSwinIR")
    parser.add_argument("--steps", type=int, default=10, help="Number of optimizer steps (default: 10)")
    parser.add_argument("--num-images", type=int, default=4, help="Number of synthetic fixtures (default: 4)")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size (default: 2)")
    parser.add_argument("--out-dir", type=str, default="runs/phase_e_swinir_smoke", help="Output directory")
    parser.add_argument("--device", type=str, default=None, help="Device to use: 'cuda', 'cpu', or auto")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(42)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"=== Phase E1: FaceSwinIR Synthetic Smoke Run ===")
    print(f"Device: {device}")

    # 1. Load config and build tiny model
    cfg = load_config("configs/face_swinir_tiny.yaml")
    cfg["train"]["batch_size"] = args.batch_size
    model = build_model(cfg).to(device)
    num_params = count_trainable_parameters(model)
    print(f"Model: {cfg['model']['name']}, Parameters: {num_params:,}")

    # 2. Synthetic dataset (pure synthetic tensors, NO real data accessed)
    dataset = FaceSRDataset(
        synthetic=True,
        synthetic_num_images=args.num_images,
        split="train",
        augment_horizontal_flip=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Evaluate initial PSNR
    all_lrs = [item["lr"] for item in dataset]
    all_hrs = [item["hr"] for item in dataset]
    batch_lr = torch.stack(all_lrs, dim=0).to(device)
    batch_hr = torch.stack(all_hrs, dim=0).to(device)

    model.eval()
    with torch.no_grad():
        init_sr = model(batch_lr)
        init_psnr, _ = calculate_psnr(init_sr, batch_hr, crop_border=4)
    print(f"Initial Untrained Model PSNR: {init_psnr:.2f} dB")

    # 3. Fast training steps
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    criterion = L1Loss()
    amp_enabled, amp_dtype, scaler = setup_amp("fp32" if device.type == "cpu" else "bf16_auto", device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running {args.steps} synthetic training steps...")
    results = train_steps(
        model=model,
        train_loader=loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=args.steps,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        scaler=scaler,
        config=cfg,
    )

    init_loss = results["initial_loss"]
    final_loss = results["final_loss"]
    print(f"Loss progression: Initial = {init_loss:.5f} -> Final = {final_loss:.5f}")
    assert torch.isfinite(torch.tensor(init_loss)), f"Initial loss is not finite: {init_loss}"
    assert torch.isfinite(torch.tensor(final_loss)), f"Final loss is not finite: {final_loss}"

    # 4. Checkpoint saving and reload verification
    ckpt_path = out_dir / "checkpoint_smoke.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=args.steps,
        config=cfg,
        save_path=ckpt_path,
        seed=42,
    )
    assert ckpt_path.is_file(), f"Failed to save checkpoint: {ckpt_path}"
    print(f"[OK] Checkpoint saved successfully: {ckpt_path}")

    # Reload model strictly
    reloaded_model = build_model(cfg).to(device)
    reloaded_opt = torch.optim.Adam(reloaded_model.parameters(), lr=cfg["train"]["lr"])
    ckpt_meta = load_checkpoint(ckpt_path, reloaded_model, reloaded_opt)
    assert ckpt_meta["step"] == args.steps

    reloaded_model.eval()
    model.eval()
    with torch.no_grad():
        out_orig = model(batch_lr)
        out_reload = reloaded_model(batch_lr)
    assert torch.allclose(out_orig, out_reload, atol=1e-5), "Reloaded model predictions mismatch"
    print(f"[OK] Strict reload verification passed")

    # 5. Save summary report
    summary = {
        "status": "PASS",
        "model": cfg["model"]["name"],
        "parameters": num_params,
        "steps": args.steps,
        "initial_loss": round(float(init_loss), 6),
        "final_loss": round(float(final_loss), 6),
        "initial_psnr": round(float(init_psnr), 4),
        "checkpoint_path": str(ckpt_path),
        "reload_verified": True,
        "real_data_accessed": False,
        "test_split_accessed": False,
    }
    summary_path = out_dir / "smoke_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved smoke summary: {summary_path}")
    print("=== Phase E1 Synthetic Smoke Test PASSED ===")


if __name__ == "__main__":
    main()
