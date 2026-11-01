"""Comprehensive Same-Split Validation Evaluator and Unbiased Visual Inspection.

Evaluates in a single pass over the 2,993 CelebA-HQ validation images:
  1. Bicubic antialias upsample
  2. ResidualSmall Baseline (30k best checkpoint)
  3. FaceSwinIR Raw (5k best checkpoint)
  4. FaceSwinIR EMA (5k best checkpoint)

Strict constraints:
  - NEVER accesses or evaluates split='test'.
  - Evaluates RGB channels with crop_border=4, data_range=1.0.
  - Computes paired deltas per image, win rates, and paired bootstrap 95% CIs.
  - Selects 6 validation samples deterministically based on manifest_checksum + seed 42.
  - Preserves prior loss-sorted visual artifacts in legacy_loss_sorted/.
"""

import argparse
import csv
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF

from face_sr.config import load_config
from face_sr.data.dataset import FaceSRDataset
from face_sr.data.degrade import bicubic_upsample
from face_sr.data.manifest import compute_manifest_checksum
from face_sr.eval.bootstrap import compute_paired_bootstrap_ci
from face_sr.eval.sample_selection import select_deterministic_validation_ids
from face_sr.inference import select_checkpoint_weights
from face_sr.metrics import calculate_psnr, calculate_ssim
from face_sr.models.registry import build_model
from face_sr.train import load_checkpoint


def run_same_split_validation(
    baseline_ckpt_path: str | Path,
    swinir_ckpt_path: str | Path,
    images_root: str | Path = "data/CelebAMask-HQ/CelebA-HQ-img",
    manifest_path: str | Path = "data/splits/manifest.csv",
    output_dir: str | Path = "runs/phase_e2b/validation_comparison",
    val_examples_dir: str | Path = "runs/phase_e2b/val_examples",
    batch_size: int = 16,
    num_workers: int = 4,
    device: Optional[torch.device] = None,
    seed: int = 42,
    mirror_to_pilot: bool = True,
) -> Dict[str, Any]:
    """Execute same-split validation and produce rigorous statistical comparison."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    baseline_ckpt_path = Path(baseline_ckpt_path)
    swinir_ckpt_path = Path(swinir_ckpt_path)
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    val_examples_dir = Path(val_examples_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    val_examples_dir.mkdir(parents=True, exist_ok=True)

    # Archive legacy visual artifacts if present
    legacy_dir = val_examples_dir / "legacy_loss_sorted"
    for item in list(val_examples_dir.glob("val_compare_id_*.png")) + list(val_examples_dir.glob("val_comparison_grid.png")):
        if item.is_file():
            legacy_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, legacy_dir / item.name)

    # 1. Deterministic Sample Selection (Model-Agnostic)
    selected_ids, sel_metadata = select_deterministic_validation_ids(
        manifest_path=manifest_path,
        seed=seed,
        num_samples=6,
    )
    print(f"[Deterministic Selection] 6 Validation IDs: {selected_ids}")

    # 2. Load Models
    print(f"Loading Baseline ResidualSmall from: {baseline_ckpt_path}")
    base_cfg = load_config("configs/final_baseline.yaml")
    base_model = build_model(base_cfg).to(device)
    load_checkpoint(baseline_ckpt_path, model=base_model)
    base_model.eval()

    print(f"Loading FaceSwinIR checkpoints from: {swinir_ckpt_path}")
    swin_cfg = load_config("configs/face_swinir.yaml")
    swin_raw_model = build_model(swin_cfg).to(device)
    swin_ema_model = build_model(swin_cfg).to(device)

    swin_ckpt = torch.load(swinir_ckpt_path, map_location="cpu", weights_only=False)
    raw_weights, _ = select_checkpoint_weights(swin_ckpt, weights_mode="raw")
    ema_weights, _ = select_checkpoint_weights(swin_ckpt, weights_mode="ema")

    swin_raw_model.load_state_dict(raw_weights)
    swin_ema_model.load_state_dict(ema_weights)
    swin_raw_model.eval()
    swin_ema_model.eval()

    # 3. Load Validation Dataset
    manifest_checksum = compute_manifest_checksum(manifest_path)
    val_dataset = FaceSRDataset(
        images_root=images_root,
        manifest_path=manifest_path,
        split="val",
    )
    print(f"Loaded validation split with {len(val_dataset)} images (Checksum: {manifest_checksum})")

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Map image_id to index in val_dataset
    id_to_idx = {int(r.image_id): idx for idx, r in enumerate(val_dataset.samples)}

    # 4. Evaluate all 2,993 validation images in a single pass
    print(f"\nEvaluating all {len(val_dataset)} validation images across Bicubic, Baseline, SwinIR Raw, SwinIR EMA...")
    records: List[Dict[str, Any]] = []

    t0 = time.time()
    with torch.no_grad():
        for b_idx, batch in enumerate(val_loader):
            lr = batch["lr"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)
            img_ids = [int(x) for x in batch["image_id"]]

            # Model inferences
            bicubic_sr = bicubic_upsample(lr).clamp(0.0, 1.0)
            baseline_sr = base_model(lr).clamp(0.0, 1.0)
            swin_raw_sr = swin_raw_model(lr).clamp(0.0, 1.0)
            swin_ema_sr = swin_ema_model(lr).clamp(0.0, 1.0)

            # Per-image PSNR and SSIM
            _, p_bic = calculate_psnr(bicubic_sr, hr, crop_border=4)
            _, s_bic = calculate_ssim(bicubic_sr, hr, crop_border=4)

            _, p_base = calculate_psnr(baseline_sr, hr, crop_border=4)
            _, s_base = calculate_ssim(baseline_sr, hr, crop_border=4)

            _, p_raw = calculate_psnr(swin_raw_sr, hr, crop_border=4)
            _, s_raw = calculate_ssim(swin_raw_sr, hr, crop_border=4)

            _, p_ema = calculate_psnr(swin_ema_sr, hr, crop_border=4)
            _, s_ema = calculate_ssim(swin_ema_sr, hr, crop_border=4)

            for i in range(len(img_ids)):
                rec = {
                    "image_id": img_ids[i],
                    "bicubic_psnr": float(p_bic[i]),
                    "bicubic_ssim": float(s_bic[i]),
                    "baseline_psnr": float(p_base[i]),
                    "baseline_ssim": float(s_base[i]),
                    "swinir_raw_psnr": float(p_raw[i]),
                    "swinir_raw_ssim": float(s_raw[i]),
                    "swinir_ema_psnr": float(p_ema[i]),
                    "swinir_ema_ssim": float(s_ema[i]),
                    "delta_psnr_raw_vs_base": float(p_raw[i] - p_base[i]),
                    "delta_ssim_raw_vs_base": float(s_raw[i] - s_base[i]),
                    "delta_psnr_ema_vs_base": float(p_ema[i] - p_base[i]),
                    "delta_ssim_ema_vs_base": float(s_ema[i] - s_base[i]),
                    "delta_psnr_ema_vs_bicubic": float(p_ema[i] - p_bic[i]),
                    "delta_ssim_ema_vs_bicubic": float(s_ema[i] - s_bic[i]),
                }
                records.append(rec)

            if (b_idx + 1) % 50 == 0 or (b_idx + 1) == len(val_loader):
                print(f"Processed batch [{b_idx + 1}/{len(val_loader)}] ({len(records)} images)...")

    eval_duration = time.time() - t0
    print(f"Completed evaluation of {len(records)} images in {eval_duration:.2f} seconds.")

    # 5. Save per-image CSV
    csv_path = output_dir / "val_metrics_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(records[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"[OK] Saved per-image metrics to: {csv_path}")

    # 6. Aggregate Statistics & Paired Bootstrap CIs
    mean_bic_p = sum(r["bicubic_psnr"] for r in records) / len(records)
    mean_bic_s = sum(r["bicubic_ssim"] for r in records) / len(records)

    mean_base_p = sum(r["baseline_psnr"] for r in records) / len(records)
    mean_base_s = sum(r["baseline_ssim"] for r in records) / len(records)

    mean_raw_p = sum(r["swinir_raw_psnr"] for r in records) / len(records)
    mean_raw_s = sum(r["swinir_raw_ssim"] for r in records) / len(records)

    mean_ema_p = sum(r["swinir_ema_psnr"] for r in records) / len(records)
    mean_ema_s = sum(r["swinir_ema_ssim"] for r in records) / len(records)

    deltas_raw_p = [r["delta_psnr_raw_vs_base"] for r in records]
    deltas_raw_s = [r["delta_ssim_raw_vs_base"] for r in records]
    deltas_ema_p = [r["delta_psnr_ema_vs_base"] for r in records]
    deltas_ema_s = [r["delta_ssim_ema_vs_base"] for r in records]
    deltas_ema_bic_p = [r["delta_psnr_ema_vs_bicubic"] for r in records]
    deltas_ema_bic_s = [r["delta_ssim_ema_vs_bicubic"] for r in records]

    ci_raw_p = compute_paired_bootstrap_ci(deltas_raw_p, seed=seed)
    ci_raw_s = compute_paired_bootstrap_ci(deltas_raw_s, seed=seed)
    ci_ema_p = compute_paired_bootstrap_ci(deltas_ema_p, seed=seed)
    ci_ema_s = compute_paired_bootstrap_ci(deltas_ema_s, seed=seed)
    ci_ema_bic_p = compute_paired_bootstrap_ci(deltas_ema_bic_p, seed=seed)

    summary = {
        "status": "PASS",
        "dataset": {
            "name": "CelebAMask-HQ",
            "split": "val",
            "num_images": len(records),
            "manifest_checksum": manifest_checksum,
            "test_split_accessed": False,
        },
        "evaluation_protocol": {
            "color_space": "RGB",
            "crop_border": 4,
            "data_range": 1.0,
        },
        "metrics": {
            "bicubic_actual": {
                "mean_psnr_db": round(mean_bic_p, 7),
                "mean_ssim": round(mean_bic_s, 7),
            },
            "residual_small_baseline": {
                "mean_psnr_db": round(mean_base_p, 7),
                "mean_ssim": round(mean_base_s, 7),
                "checkpoint": str(baseline_ckpt_path),
            },
            "face_swinir_raw": {
                "mean_psnr_db": round(mean_raw_p, 7),
                "mean_ssim": round(mean_raw_s, 7),
                "delta_vs_baseline_db": round(mean_raw_p - mean_base_p, 7),
                "delta_ssim_vs_baseline": round(mean_raw_s - mean_base_s, 7),
                "bootstrap_ci_95": {
                    "psnr": [ci_raw_p["ci_lower"], ci_raw_p["ci_upper"]],
                    "ssim": [ci_raw_s["ci_lower"], ci_raw_s["ci_upper"]],
                },
                "win_rate_vs_baseline_pct": ci_raw_p["win_rate_pct"],
            },
            "face_swinir_ema": {
                "mean_psnr_db": round(mean_ema_p, 7),
                "mean_ssim": round(mean_ema_s, 7),
                "delta_vs_baseline_db": round(mean_ema_p - mean_base_p, 7),
                "delta_ssim_vs_baseline": round(mean_ema_s - mean_base_s, 7),
                "delta_vs_bicubic_db": round(mean_ema_p - mean_bic_p, 7),
                "bootstrap_ci_95": {
                    "psnr": [ci_ema_p["ci_lower"], ci_ema_p["ci_upper"]],
                    "ssim": [ci_ema_s["ci_lower"], ci_ema_s["ci_upper"]],
                },
                "win_rate_vs_baseline_pct": ci_ema_p["win_rate_pct"],
                "win_rate_vs_bicubic_pct": ci_ema_bic_p["win_rate_pct"],
            },
        },
        "bootstrap_statistics": {
            "swinir_raw_vs_baseline_psnr": ci_raw_p,
            "swinir_raw_vs_baseline_ssim": ci_raw_s,
            "swinir_ema_vs_baseline_psnr": ci_ema_p,
            "swinir_ema_vs_baseline_ssim": ci_ema_s,
        },
        "sample_selection_metadata": sel_metadata,
        "evaluation_wallclock_seconds": round(eval_duration, 2),
    }

    summary_path = output_dir / "val_comparison_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved validation summary to: {summary_path}")

    # 7. Generate Unbiased Visual Comparison Panels for the 6 Deterministic IDs
    panel_images: List[Image.Image] = []
    selected_metrics_list = []

    for s_id in selected_ids:
        dataset_idx = id_to_idx[s_id]
        sample = val_dataset[dataset_idx]

        lr_tensor = sample["lr"].unsqueeze(0).to(device)
        hr_tensor = sample["hr"].unsqueeze(0).to(device)

        with torch.no_grad():
            lr_nearest_tensor = torch.nn.functional.interpolate(lr_tensor, scale_factor=4, mode="nearest")
            bicubic_tensor = bicubic_upsample(lr_tensor).clamp(0.0, 1.0)
            base_sr_tensor = base_model(lr_tensor).clamp(0.0, 1.0)
            swin_ema_sr_tensor = swin_ema_model(lr_tensor).clamp(0.0, 1.0)

            bic_p, _ = calculate_psnr(bicubic_tensor, hr_tensor, crop_border=4)
            bic_s, _ = calculate_ssim(bicubic_tensor, hr_tensor, crop_border=4)
            base_p, _ = calculate_psnr(base_sr_tensor, hr_tensor, crop_border=4)
            base_s, _ = calculate_ssim(base_sr_tensor, hr_tensor, crop_border=4)
            swin_p, _ = calculate_psnr(swin_ema_sr_tensor, hr_tensor, crop_border=4)
            swin_s, _ = calculate_ssim(swin_ema_sr_tensor, hr_tensor, crop_border=4)

        selected_metrics_list.append({
            "image_id": s_id,
            "bicubic_psnr": round(float(bic_p), 2),
            "bicubic_ssim": round(float(bic_s), 4),
            "baseline_psnr": round(float(base_p), 2),
            "baseline_ssim": round(float(base_s), 4),
            "swinir_ema_psnr": round(float(swin_p), 2),
            "swinir_ema_ssim": round(float(swin_s), 4),
            "gain_over_bicubic_db": round(float(swin_p - bic_p), 2),
            "gain_over_baseline_db": round(float(swin_p - base_p), 2),
        })

        # Concatenate 5 panels: LR Nearest | Bicubic | ResidualSmall | FaceSwinIR EMA | Target HR
        panels = torch.cat([
            lr_nearest_tensor[0].cpu(),
            bicubic_tensor[0].cpu(),
            base_sr_tensor[0].cpu(),
            swin_ema_sr_tensor[0].cpu(),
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
            f"5. Target HR [ID: {s_id} (deterministic)]",
        ]
        for col_idx, lbl in enumerate(labels):
            x = col_idx * 256 + 8
            y = 10
            draw.text((x, y), lbl, fill=(240, 240, 240))

        out_img_path = val_examples_dir / f"val_compare_id_{s_id}.png"
        canvas.save(out_img_path)
        panel_images.append(canvas)
        print(f"Saved deterministic visual panel: {out_img_path}")

    # Combine into 6-row master grid
    if panel_images:
        grid_w = panel_images[0].width
        row_h = panel_images[0].height
        grid_h = row_h * len(panel_images)
        master_grid = Image.new("RGB", (grid_w, grid_h))
        for r_idx, p_img in enumerate(panel_images):
            master_grid.paste(p_img, (0, r_idx * row_h))
        grid_path = val_examples_dir / "val_comparison_grid.png"
        master_grid.save(grid_path)
        print(f"[OK] Saved master comparison grid to: {grid_path}")

    visuals_report = {
        "status": "PASS",
        "sample_selection": sel_metadata,
        "selected_samples": selected_metrics_list,
        "master_grid": str(val_examples_dir / "val_comparison_grid.png"),
        "legacy_artifacts_archived_at": str(legacy_dir),
        "test_split_accessed": False,
    }
    visuals_report_path = val_examples_dir / "visuals_report.json"
    with open(visuals_report_path, "w", encoding="utf-8") as f:
        json.dump(visuals_report, f, indent=2)

    if mirror_to_pilot:
        pilot_val_examples = Path("runs/phase_e2b/pilot_5k_b32/val_examples")
        if pilot_val_examples.exists():
            for f in val_examples_dir.glob("*.png"):
                shutil.copy2(f, pilot_val_examples / f.name)
            shutil.copy2(visuals_report_path, pilot_val_examples / "visuals_report.json")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate same-split validation comparison and generate unbiased visuals.")
    parser.add_argument("--baseline-checkpoint", type=str, default="runs/final_baseline/best.pt")
    parser.add_argument("--swinir-checkpoint", type=str, default="runs/phase_e2b/pilot_5k_b32/best.pt")
    parser.add_argument("--images-root", type=str, default="data/CelebAMask-HQ/CelebA-HQ-img")
    parser.add_argument("--manifest-path", type=str, default="data/splits/manifest.csv")
    parser.add_argument("--output-dir", type=str, default="runs/phase_e2b/validation_comparison")
    parser.add_argument("--val-examples-dir", type=str, default="runs/phase_e2b/val_examples")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = run_same_split_validation(
        baseline_ckpt_path=args.baseline_checkpoint,
        swinir_ckpt_path=args.swinir_checkpoint,
        images_root=args.images_root,
        manifest_path=args.manifest_path,
        output_dir=args.output_dir,
        val_examples_dir=args.val_examples_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print("\n=== Validation Evaluation Summary ===")
    print(f"Bicubic Actual Mean:     PSNR={res['metrics']['bicubic_actual']['mean_psnr_db']} dB, SSIM={res['metrics']['bicubic_actual']['mean_ssim']}")
    print(f"ResidualSmall Baseline:  PSNR={res['metrics']['residual_small_baseline']['mean_psnr_db']} dB, SSIM={res['metrics']['residual_small_baseline']['mean_ssim']}")
    print(f"FaceSwinIR Raw:          PSNR={res['metrics']['face_swinir_raw']['mean_psnr_db']} dB (delta: {res['metrics']['face_swinir_raw']['delta_vs_baseline_db']:+.4f} dB, win rate: {res['metrics']['face_swinir_raw']['win_rate_vs_baseline_pct']}%)")
    print(f"FaceSwinIR EMA:          PSNR={res['metrics']['face_swinir_ema']['mean_psnr_db']} dB (delta: {res['metrics']['face_swinir_ema']['delta_vs_baseline_db']:+.4f} dB, win rate: {res['metrics']['face_swinir_ema']['win_rate_vs_baseline_pct']}%)")


if __name__ == "__main__":
    main()
