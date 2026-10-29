"""Smoke run: Complete 8-image deterministic structured synthetic vertical slice."""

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
from face_sr.seed import get_environment_report, seed_everything
from face_sr.train import load_checkpoint, save_checkpoint, setup_amp, train_steps


def parse_args():
    parser = argparse.ArgumentParser(description="Run deterministic synthetic vertical slice")
    parser.add_argument("--synthetic", action="store_true", required=True, help="Use synthetic fixtures")
    parser.add_argument("--num-images", type=int, default=8, help="Number of fixture images (default: 8)")
    parser.add_argument("--steps", type=int, default=100, help="Number of optimizer steps (default: 100)")
    parser.add_argument("--verify-reload", action="store_true", help="Verify checkpoint save/reload prediction and optimizer resume equivalence")
    parser.add_argument("--metric", type=str, default="psnr", choices=["psnr"], help="Evaluation metric")
    parser.add_argument("--device", type=str, default=None, help="Device to use: 'cuda', 'cpu', or auto")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--out-dir", type=str, default="runs/smoke_slice", help="Output directory for checkpoints and summary")
    return parser.parse_args()


def verify_optimizer_state_equivalence(opt1: torch.optim.Optimizer, opt2: torch.optim.Optimizer) -> None:
    """Strictly assert internal optimizer states (exp_avg, exp_avg_sq, step) match."""
    state1 = opt1.state_dict()["state"]
    state2 = opt2.state_dict()["state"]
    assert len(state1) == len(state2), f"Optimizer state dict size mismatch: {len(state1)} vs {len(state2)}"
    for param_id in state1:
        assert param_id in state2, f"Param ID {param_id} missing in reloaded optimizer"
        p_state1 = state1[param_id]
        p_state2 = state2[param_id]
        for key in p_state1:
            assert key in p_state2, f"State key '{key}' missing for param {param_id}"
            val1 = p_state1[key]
            val2 = p_state2[key]
            if isinstance(val1, torch.Tensor):
                assert torch.allclose(val1, val2, atol=1e-6), f"Mismatch in optimizer tensor '{key}' for param {param_id}"
            else:
                assert val1 == val2, f"Mismatch in optimizer scalar '{key}' for param {param_id}: {val1} != {val2}"


def main():
    args = parse_args()
    seed_everything(42)

    # 1. Device selection
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Vertical Slice Smoke Run ===")
    print(f"Device: {device}")
    env_report = get_environment_report()
    print(f"Environment: Python {env_report['python_version']}, PyTorch {env_report['torch_version']}, CUDA: {env_report['cuda_available']}")

    # 2. Config & Model
    cfg = load_config("configs/residual_small.yaml")
    cfg["train"]["lr"] = args.lr
    cfg["train"]["batch_size"] = args.batch_size
    model = build_model(cfg).to(device)
    num_params = count_trainable_parameters(model)
    print(f"Model: {cfg['model']['name']}, Parameters: {num_params:,}")

    # 3. Deterministic Structured Synthetic Dataset
    dataset = FaceSRDataset(
        synthetic=True,
        synthetic_num_images=args.num_images,
        split="train",
        augment_horizontal_flip=False,  # deterministic overfit evaluation
    )
    assert len(dataset) == args.num_images, f"Expected {args.num_images} fixtures, got {len(dataset)}"
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Evaluate Initial Baseline PSNR
    all_lrs = []
    all_hrs = []
    for item in dataset:
        all_lrs.append(item["lr"])
        all_hrs.append(item["hr"])
    batch_lr = torch.stack(all_lrs, dim=0).to(device)
    batch_hr = torch.stack(all_hrs, dim=0).to(device)

    # Bicubic baseline PSNR
    bicubic_sr = bicubic_upsample(batch_lr, hr_size=256)
    bicubic_psnr, _ = calculate_psnr(bicubic_sr, batch_hr, crop_border=4)
    print(f"Initial Bicubic Baseline PSNR (RGB, crop=4): {bicubic_psnr:.2f} dB")

    # Initial Untrained Model PSNR
    model.eval()
    with torch.no_grad():
        initial_sr = model(batch_lr)
        initial_psnr, _ = calculate_psnr(initial_sr, batch_hr, crop_border=4)
    print(f"Initial Untrained Model PSNR (RGB, crop=4): {initial_psnr:.2f} dB")

    # 4. Training Loop (L1 overfit on 8 samples)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = L1Loss()
    amp_enabled, amp_dtype, scaler = setup_amp(cfg["train"].get("amp", "bf16_auto"), device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Starting L1 training for {args.steps} steps...")
    train_results = train_steps(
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

    init_loss = train_results["initial_loss"]
    final_loss = train_results["final_loss"]
    print(f"Loss progression: Initial (first 5 steps avg) = {init_loss:.5f} -> Final (last 5 steps avg) = {final_loss:.5f}")
    assert final_loss < init_loss, f"Training loss failed to decrease: {init_loss} to {final_loss}"
    print("Verification: Training loss decreased meaningfully [PASS]")

    # 5. Post-training PSNR
    model.eval()
    with torch.no_grad():
        trained_sr = model(batch_lr)
        post_psnr, per_img_psnr = calculate_psnr(trained_sr, batch_hr, crop_border=4)
    print(f"Post-Training Model PSNR (RGB, crop=4): {post_psnr:.2f} dB")

    # 6. Checkpoint Save, Reload Verification, and Optimizer Resume Demonstration
    reload_verified = False
    optimizer_resume_verified = False
    if args.verify_reload:
        ckpt_path = out_dir / "checkpoint_vertical_slice.pt"
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            step=args.steps,
            config=cfg,
            save_path=ckpt_path,
            seed=42,
            scaler=scaler,
        )
        print(f"Saved checkpoint to {ckpt_path}")

        # Instantiate fresh model and optimizer
        fresh_model = build_model(cfg).to(device)
        fresh_optimizer = torch.optim.Adam(fresh_model.parameters(), lr=args.lr)
        loaded_ckpt = load_checkpoint(ckpt_path, fresh_model, optimizer=fresh_optimizer, scaler=scaler)
        restored_step = loaded_ckpt["step"]
        assert restored_step == args.steps, f"Restored step mismatch: {restored_step} != {args.steps}"

        # 6a. Evaluate prediction equivalence on fixed batch
        fresh_model.eval()
        with torch.no_grad():
            fresh_sr = fresh_model(batch_lr)
            orig_sr = model(batch_lr)

        max_diff = torch.max(torch.abs(orig_sr - fresh_sr)).item()
        assert torch.allclose(orig_sr, fresh_sr, atol=1e-5), f"Prediction mismatch after reload: max diff {max_diff}"
        print(f"Reload verification: Predictions numerically identical (max diff: {max_diff:.2e}) [PASS]")

        # 6b. Verify internal optimizer states match
        verify_optimizer_state_equivalence(optimizer, fresh_optimizer)
        print(f"Reload verification: Internal Adam states (exp_avg, exp_avg_sq, step) match [PASS]")

        # 6c. Prove optimizer resume: Execute 1 subsequent step on both models and check identical trajectory
        model.train()
        fresh_model.train()

        sub_lr = batch_lr[:2]
        sub_hr = batch_hr[:2]

        # Step on original
        optimizer.zero_grad()
        loss1 = criterion(model(sub_lr), sub_hr)
        loss1.backward()
        optimizer.step()

        # Step on reloaded
        fresh_optimizer.zero_grad()
        loss2 = criterion(fresh_model(sub_lr), sub_hr)
        loss2.backward()
        fresh_optimizer.step()

        assert abs(loss1.item() - loss2.item()) < 1e-6, f"Loss mismatch on resumed step: {loss1.item()} vs {loss2.item()}"

        # Check weights remain identical after step
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), fresh_model.named_parameters()):
            diff = torch.max(torch.abs(p1 - p2)).item()
            assert torch.allclose(p1, p2, atol=1e-5), f"Parameter {n1} diverged after resumed step (max diff: {diff})"

        print(f"Reload verification: Resumed step equivalence proved (loss diff: {abs(loss1.item() - loss2.item()):.2e}) [PASS]")
        reload_verified = True
        optimizer_resume_verified = True

    # 7. Summary Report
    summary = {
        "status": "PASS",
        "phase": "Phase 3 Vertical Slice",
        "synthetic_num_images": args.num_images,
        "steps": args.steps,
        "model": cfg["model"]["name"],
        "parameters": num_params,
        "device": str(device),
        "initial_loss": init_loss,
        "final_loss": final_loss,
        "bicubic_baseline_psnr": bicubic_psnr,
        "initial_model_psnr": initial_psnr,
        "post_training_psnr": post_psnr,
        "reload_verified": reload_verified,
        "optimizer_resume_verified": optimizer_resume_verified,
        "environment": env_report,
    }

    summary_file = out_dir / "summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary written to {summary_file}")
    print("=== Vertical Slice Gate: ALL CRITERIA PASSED ===")


if __name__ == "__main__":
    main()
