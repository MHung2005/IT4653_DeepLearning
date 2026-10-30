"""Evaluation script for Milestone D on the official CelebAMask-HQ Test Set (2,824 images).

Evaluates Bicubic Baseline, Residual Baseline CNN, and Spatial Attention CNN.
Computes per-image PSNR and SSIM, generates full CSV, summary JSON, and 6-10 comparison figures.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from face_sr.data.dataset import FaceSRDataset
from face_sr.data.degrade import bicubic_upsample
from face_sr.data.manifest import compute_manifest_checksum
from face_sr.metrics import calculate_psnr, calculate_ssim
from face_sr.models.registry import build_model, count_trainable_parameters


def validate_evaluation_preconditions(
    base_data: Dict[str, Any],
    attn_data: Dict[str, Any],
    manifest_path: str | Path,
    expected_test_images: int = 2824,
) -> Dict[str, Any]:
    """Validate all provenance, role, checksum, and protocol invariants before evaluation.

    Checks:
    1. Checkpoint roles:
       - Baseline model: config attention=False, state_dict contains no attn_conv weights.
       - Attention model: config attention=True, state_dict contains attn_conv weights.
    2. Checkpoint manifest checksums match each other.
    3. Checkpoint manifest checksum matches the actual SHA-256 of the provided manifest file.
    4. Training protocol and configuration equivalence:
       - Matching seed and training steps.
       - Matching data configuration.
       - Matching train configuration (lr, batch size, optimizer, amp, etc.).
       - Matching model backbone configuration (channels, blocks, scale, etc., except name and attention).
    5. Test split integrity:
       - Manifest contains exactly expected_test_images unique IDs in split='test' (default 2,824).
       - No duplicate IDs within the test split.

    Raises:
        ValueError: If any precondition is violated.
    """
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_file}")

    # 1. Role validation
    base_cfg = base_data.get("config", {})
    attn_cfg = attn_data.get("config", {})

    base_model_cfg = base_cfg.get("model", {})
    attn_model_cfg = attn_cfg.get("model", {})

    if base_model_cfg.get("attention") is not False:
        raise ValueError(
            f"Baseline checkpoint role violation: expected model.attention=False, but got {base_model_cfg.get('attention')}"
        )
    base_state = base_data.get("model_state_dict", {})
    if any("attn_conv" in k for k in base_state.keys()):
        raise ValueError("Baseline checkpoint role violation: state_dict contains attention weights (attn_conv.*)")

    if attn_model_cfg.get("attention") is not True:
        raise ValueError(
            f"Attention checkpoint role violation: expected model.attention=True, but got {attn_model_cfg.get('attention')}"
        )
    attn_state = attn_data.get("model_state_dict", {})
    if not any("attn_conv" in k for k in attn_state.keys()):
        raise ValueError("Attention checkpoint role violation: state_dict is missing attention weights (attn_conv.*)")

    # 2. Checksum match between checkpoints
    base_checksum = base_data.get("manifest_checksum")
    attn_checksum = attn_data.get("manifest_checksum")
    if not base_checksum:
        raise ValueError("Baseline checkpoint missing 'manifest_checksum' metadata")
    if not attn_checksum:
        raise ValueError("Attention checkpoint missing 'manifest_checksum' metadata")
    if base_checksum != attn_checksum:
        raise ValueError(
            f"Manifest checksum mismatch between checkpoints:\n"
            f"  Baseline:  {base_checksum}\n"
            f"  Attention: {attn_checksum}"
        )

    # 3. Checksum matches actual manifest file SHA-256
    actual_checksum = compute_manifest_checksum(manifest_file)
    if base_checksum != actual_checksum:
        raise ValueError(
            f"Checkpoint manifest checksum does not match actual manifest file SHA-256:\n"
            f"  Checkpoint: {base_checksum}\n"
            f"  Manifest:   {actual_checksum}"
        )

    # 4. Protocol consistency (seed, steps, train/data/backbone configs)
    base_seed = base_data.get("seed")
    attn_seed = attn_data.get("seed")
    if base_seed != attn_seed:
        raise ValueError(f"Seed mismatch between checkpoints: baseline={base_seed} vs attention={attn_seed}")

    base_step = base_data.get("step")
    attn_step = attn_data.get("step")
    if base_step != attn_step:
        raise ValueError(f"Step count mismatch between checkpoints: baseline={base_step} vs attention={attn_step}")

    for key in ("scale", "input_size", "output_size", "seed"):
        if (key in base_cfg or key in attn_cfg) and base_cfg.get(key) != attn_cfg.get(key):
            raise ValueError(f"Config field '{key}' mismatch: baseline={base_cfg.get(key)} vs attention={attn_cfg.get(key)}")

    if base_cfg.get("data") != attn_cfg.get("data"):
        raise ValueError(
            f"Data configuration mismatch between checkpoints:\n"
            f"  Baseline:  {base_cfg.get('data')}\n"
            f"  Attention: {attn_cfg.get('data')}"
        )

    if base_cfg.get("train") != attn_cfg.get("train"):
        raise ValueError(
            f"Training protocol mismatch between checkpoints:\n"
            f"  Baseline:  {base_cfg.get('train')}\n"
            f"  Attention: {attn_cfg.get('train')}"
        )

    base_bb = {k: v for k, v in base_model_cfg.items() if k not in ("name", "attention")}
    attn_bb = {k: v for k, v in attn_model_cfg.items() if k not in ("name", "attention")}
    if base_bb != attn_bb:
        raise ValueError(
            f"Model backbone configuration mismatch:\n"
            f"  Baseline:  {base_bb}\n"
            f"  Attention: {attn_bb}"
        )

    if base_cfg.get("metrics") != attn_cfg.get("metrics"):
        raise ValueError(
            f"Metrics configuration mismatch between checkpoints:\n"
            f"  Baseline:  {base_cfg.get('metrics')}\n"
            f"  Attention: {attn_cfg.get('metrics')}"
        )

    # 5. Test split validation
    test_ids: List[str] = []
    with open(manifest_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split") == "test":
                test_ids.append(str(row["image_id"]))

    if len(test_ids) != expected_test_images:
        raise ValueError(
            f"Test split count mismatch: expected {expected_test_images} images, found {len(test_ids)} in {manifest_file}"
        )

    unique_ids = set(test_ids)
    if len(unique_ids) != len(test_ids):
        raise ValueError(
            f"Test split contains {len(test_ids) - len(unique_ids)} duplicate image IDs in {manifest_file}"
        )

    return {
        "num_test_images": len(test_ids),
        "manifest_checksum": actual_checksum,
        "seed": base_seed,
        "steps": base_step,
    }


def create_annotated_panel(
    lr_disp: torch.Tensor,
    bicubic: torch.Tensor,
    baseline: torch.Tensor,
    attention: torch.Tensor,
    hr: torch.Tensor,
    image_id: str,
    bic_p: float,
    base_p: float,
    attn_p: float,
    bic_s: float,
    base_s: float,
    attn_s: float,
) -> Image.Image:
    """Create a 5-panel comparison image (1280x256) with metrics header."""
    panels = torch.cat([lr_disp, bicubic, baseline, attention, hr], dim=-1)
    img = TF.to_pil_image(panels)

    # Create image with header banner
    banner_height = 36
    total_w = 1280
    total_h = 256 + banner_height
    canvas = Image.new("RGB", (total_w, total_h), color=(30, 30, 30))
    canvas.paste(img, (0, banner_height))

    draw = ImageDraw.Draw(canvas)
    labels = [
        "1. LR Preview (64×64)",
        f"2. Bicubic ({bic_p:.2f}dB / {bic_s:.4f})",
        f"3. Baseline ({base_p:.2f}dB / {base_s:.4f})",
        f"4. Attention ({attn_p:.2f}dB / {attn_s:.4f})",
        f"5. Target HR (ID: {image_id})",
    ]
    for i, label in enumerate(labels):
        x = i * 256 + 10
        y = 10
        draw.text((x, y), label, fill=(240, 240, 240))

    return canvas


def main():
    parser = argparse.ArgumentParser(description="Run Milestone D evaluation on Test Set")
    parser.add_argument(
        "--baseline-checkpoint",
        type=str,
        default="runs/final_baseline/best.pt",
        help="Path to trained baseline best checkpoint",
    )
    parser.add_argument(
        "--attention-checkpoint",
        type=str,
        default="runs/final_attention/best.pt",
        help="Path to trained attention best checkpoint",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/splits/manifest.csv",
        help="Path to official manifest CSV",
    )
    parser.add_argument(
        "--images-root",
        type=str,
        default="data/CelebAMask-HQ/CelebA-HQ-img",
        help="Path to CelebA-HQ image folder",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/milestone_d",
        help="Output directory for reports and figures",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for test evaluation",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cuda' or 'cpu')",
    )
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using evaluation device: {device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comparisons_dir = out_dir / "comparisons"
    comparisons_dir.mkdir(parents=True, exist_ok=True)

    base_ckpt_path = Path(args.baseline_checkpoint)
    attn_ckpt_path = Path(args.attention_checkpoint)
    manifest_path = Path(args.manifest)

    if not base_ckpt_path.is_file():
        raise FileNotFoundError(f"Baseline checkpoint not found: {base_ckpt_path}")
    if not attn_ckpt_path.is_file():
        raise FileNotFoundError(f"Attention checkpoint not found: {attn_ckpt_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    # Load and validate checkpoints
    base_data = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    attn_data = torch.load(attn_ckpt_path, map_location="cpu", weights_only=False)

    print("\n=== Validating Evaluation Preconditions ===")
    val_info = validate_evaluation_preconditions(
        base_data=base_data,
        attn_data=attn_data,
        manifest_path=manifest_path,
        expected_test_images=2824,
    )
    print(f"[OK] Precondition validation passed: {val_info}")

    print("\n=== Checkpoint Verification ===")
    print(f"Baseline Checkpoint: {base_ckpt_path}")
    print(f"  Step: {base_data.get('step')}, Best Val PSNR: {base_data.get('best_val_psnr'):.4f} dB")
    print(f"  Commit: {base_data.get('git_commit')}, Manifest SHA-256: {base_data.get('manifest_checksum')}")
    print(f"  Train Time: {base_data.get('train_time_seconds')} s")

    print(f"\nAttention Checkpoint: {attn_ckpt_path}")
    print(f"  Step: {attn_data.get('step')}, Best Val PSNR: {attn_data.get('best_val_psnr'):.4f} dB")
    print(f"  Commit: {attn_data.get('git_commit')}, Manifest SHA-256: {attn_data.get('manifest_checksum')}")
    print(f"  Train Time: {attn_data.get('train_time_seconds')} s")

    # Instantiate models
    base_cfg = base_data.get("config", {"model": {"name": "residual_small", "attention": False}})
    base_model = build_model(base_cfg).to(device)
    base_model.load_state_dict(base_data["model_state_dict"])
    base_model.eval()

    attn_cfg = attn_data.get("config", {"model": {"name": "face_attn_sr", "attention": True}})
    attn_model = build_model(attn_cfg).to(device)
    attn_model.load_state_dict(attn_data["model_state_dict"])
    attn_model.eval()

    base_params = count_trainable_parameters(base_model)
    attn_params = count_trainable_parameters(attn_model)
    print(f"\nParameter Counts: Baseline = {base_params:,} | Attention = {attn_params:,} (Delta = +{attn_params - base_params:,})")

    # Load official test set (strictly split='test')
    test_dataset = FaceSRDataset(
        images_root=args.images_root,
        manifest_path=manifest_path,
        split="test",
    )
    print(f"\nLoaded Test Dataset: {len(test_dataset)} images (Split: test strictly)")
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
    )

    records: List[Dict[str, Any]] = []
    cached_samples: Dict[str, Dict[str, Any]] = {}

    print("\nRunning single-pass evaluation across all test images...")
    with torch.no_grad():
        for b_idx, batch in enumerate(test_loader):
            lr = batch["lr"].to(device)
            hr = batch["hr"].to(device)
            image_ids = batch["image_id"]

            # Bicubic
            bicubic_sr = bicubic_upsample(lr, hr_size=256).clamp(0.0, 1.0)
            _, bic_psnrs = calculate_psnr(bicubic_sr, hr, crop_border=4)
            _, bic_ssims = calculate_ssim(bicubic_sr, hr, crop_border=4)

            # Baseline
            base_sr = base_model(lr).clamp(0.0, 1.0)
            _, base_psnrs = calculate_psnr(base_sr, hr, crop_border=4)
            _, base_ssims = calculate_ssim(base_sr, hr, crop_border=4)

            # Attention
            attn_sr = attn_model(lr).clamp(0.0, 1.0)
            _, attn_psnrs = calculate_psnr(attn_sr, hr, crop_border=4)
            _, attn_ssims = calculate_ssim(attn_sr, hr, crop_border=4)

            for i, img_id in enumerate(image_ids):
                bp = base_psnrs[i]
                ap = attn_psnrs[i]
                cp = bic_psnrs[i]
                bs = base_ssims[i]
                as_ = attn_ssims[i]
                cs = bic_ssims[i]

                delta_p = ap - bp
                delta_s = as_ - bs

                records.append({
                    "image_id": img_id,
                    "bicubic_psnr": cp,
                    "baseline_psnr": bp,
                    "attention_psnr": ap,
                    "bicubic_ssim": cs,
                    "baseline_ssim": bs,
                    "attention_ssim": as_,
                    "psnr_gain_baseline": bp - cp,
                    "psnr_gain_attn": ap - cp,
                    "psnr_delta_attn_minus_base": delta_p,
                    "ssim_delta_attn_minus_base": delta_s,
                })

                # Cache some candidate images for visual comparisons
                if len(cached_samples) < 500:
                    cached_samples[img_id] = {
                        "lr": lr[i].cpu(),
                        "bicubic": bicubic_sr[i].cpu(),
                        "baseline": base_sr[i].cpu(),
                        "attention": attn_sr[i].cpu(),
                        "hr": hr[i].cpu(),
                        "bic_p": cp,
                        "base_p": bp,
                        "attn_p": ap,
                        "bic_s": cs,
                        "base_s": bs,
                        "attn_s": as_,
                    }

            if (b_idx + 1) % 20 == 0 or (b_idx + 1) == len(test_loader):
                print(f"  Processed {len(records)}/{len(test_dataset)} test images...")

    # Save CSV
    df = pd.DataFrame(records)
    csv_path = out_dir / "test_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[OK] Saved per-image metrics to: {csv_path}")

    # Summary Statistics
    mean_bic_p = df["bicubic_psnr"].mean()
    mean_base_p = df["baseline_psnr"].mean()
    mean_attn_p = df["attention_psnr"].mean()

    mean_bic_s = df["bicubic_ssim"].mean()
    mean_base_s = df["baseline_ssim"].mean()
    mean_attn_s = df["attention_ssim"].mean()

    p_better = (df["psnr_delta_attn_minus_base"] > 0).mean() * 100
    p_worse = (df["psnr_delta_attn_minus_base"] < 0).mean() * 100
    p_equal = (df["psnr_delta_attn_minus_base"] == 0).mean() * 100

    summary: Dict[str, Any] = {
        "dataset": {
            "name": "CelebAMask-HQ",
            "split": "test",
            "num_images": len(df),
            "manifest_checksum": base_data.get("manifest_checksum"),
        },
        "metric_specification": {
            "color_space": "RGB",
            "crop_border": 4,
            "data_range": 1.0,
            "psnr": "Peak Signal-to-Noise Ratio on RGB channels after cropping 4 border pixels",
            "ssim": "Structural Similarity Index with 2D Gaussian filter (window_size=11, sigma=1.5, K1=0.01, K2=0.03) on RGB channels after cropping 4 border pixels",
        },
        "models": {
            "bicubic": {
                "name": "Bicubic Antialias Baseline",
                "parameters": 0,
                "test_mean_psnr_db": round(mean_bic_p, 4),
                "test_mean_ssim": round(mean_bic_s, 4),
            },
            "baseline": {
                "name": "ResidualSmall (attention=false)",
                "checkpoint": str(base_ckpt_path),
                "parameters": base_params,
                "seed": base_data.get("seed"),
                "git_commit": base_data.get("git_commit"),
                "manifest_checksum": base_data.get("manifest_checksum"),
                "train_steps": base_data.get("step"),
                "train_time_seconds": base_data.get("train_time_seconds"),
                "best_val_psnr_db": round(base_data.get("best_val_psnr", 0), 4),
                "test_mean_psnr_db": round(mean_base_p, 4),
                "test_mean_ssim": round(mean_base_s, 4),
                "gain_psnr_vs_bicubic_db": round(mean_base_p - mean_bic_p, 4),
                "gain_ssim_vs_bicubic": round(mean_base_s - mean_bic_s, 4),
            },
            "attention": {
                "name": "FaceAttnSR (attention=true)",
                "checkpoint": str(attn_ckpt_path),
                "parameters": attn_params,
                "seed": attn_data.get("seed"),
                "git_commit": attn_data.get("git_commit"),
                "manifest_checksum": attn_data.get("manifest_checksum"),
                "train_steps": attn_data.get("step"),
                "train_time_seconds": attn_data.get("train_time_seconds"),
                "best_val_psnr_db": round(attn_data.get("best_val_psnr", 0), 4),
                "test_mean_psnr_db": round(mean_attn_p, 4),
                "test_mean_ssim": round(mean_attn_s, 4),
                "gain_psnr_vs_bicubic_db": round(mean_attn_p - mean_bic_p, 4),
                "gain_ssim_vs_bicubic": round(mean_attn_s - mean_bic_s, 4),
            },
        },
        "comparison": {
            "parameter_delta": attn_params - base_params,
            "parameter_delta_pct": round((attn_params - base_params) / base_params * 100, 2),
            "psnr_delta_db": round(mean_attn_p - mean_base_p, 4),
            "ssim_delta": round(mean_attn_s - mean_base_s, 4),
            "pct_images_attention_higher_psnr": round(p_better, 2),
            "pct_images_attention_lower_psnr": round(p_worse, 2),
            "pct_images_equal_psnr": round(p_equal, 2),
        },
    }

    json_path = out_dir / "summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved summary statistics to: {json_path}")

    # Select 6-10 diverse samples:
    # 4 top positive delta (attention wins), 4 top negative delta (attention loses), 2 near zero
    df_sorted = df.sort_values(by="psnr_delta_attn_minus_base", ascending=False)
    pos_samples = [row["image_id"] for _, row in df_sorted.head(15).iterrows() if row["image_id"] in cached_samples][:4]
    neg_samples = [row["image_id"] for _, row in df_sorted.tail(15).iterrows() if row["image_id"] in cached_samples][:4]
    mid_idx = len(df_sorted) // 2
    mid_samples = [row["image_id"] for _, row in df_sorted.iloc[mid_idx - 10:mid_idx + 10].iterrows() if row["image_id"] in cached_samples][:2]

    selected_ids = pos_samples + neg_samples + mid_samples
    print(f"\nGenerating {len(selected_ids)} representative 5-panel comparisons (honest reporting)...")

    panel_images: List[Image.Image] = []
    for s_id in selected_ids:
        s_data = cached_samples[s_id]
        lr_disp = TF.resize(
            s_data["lr"],
            [256, 256],
            interpolation=InterpolationMode.NEAREST,
        ).clamp(0.0, 1.0)

        panel_img = create_annotated_panel(
            lr_disp=lr_disp,
            bicubic=s_data["bicubic"],
            baseline=s_data["baseline"],
            attention=s_data["attention"],
            hr=s_data["hr"],
            image_id=str(s_id),
            bic_p=s_data["bic_p"],
            base_p=s_data["base_p"],
            attn_p=s_data["attn_p"],
            bic_s=s_data["bic_s"],
            base_s=s_data["base_s"],
            attn_s=s_data["attn_s"],
        )
        panel_path = comparisons_dir / f"compare_id_{s_id}.png"
        panel_img.save(panel_path)
        panel_images.append(panel_img)

    # Combine into a master multi-row grid
    if panel_images:
        grid_w = panel_images[0].width
        row_h = panel_images[0].height
        grid_h = row_h * len(panel_images)
        grid_canvas = Image.new("RGB", (grid_w, grid_h))
        for r_idx, p_img in enumerate(panel_images):
            grid_canvas.paste(p_img, (0, r_idx * row_h))
        grid_path = out_dir / "visual_comparison_grid.png"
        grid_canvas.save(grid_path)
        print(f"[OK] Saved master comparison grid ({len(panel_images)} rows) to: {grid_path}")

    # Print Terminal Table
    print("\n" + "=" * 80)
    print("                     OFFICIAL TEST SET BENCHMARK RESULTS")
    print("                Dataset: CelebAMask-HQ Test Split (2,824 images)")
    print("=" * 80)
    print(f"{'Method':<28} | {'Params':<10} | {'Test PSNR':<11} | {'Test SSIM':<10} | {'PSNR Gain':<10}")
    print("-" * 80)
    print(f"{'Bicubic (Baseline)':<28} | {'0':<10} | {mean_bic_p:>9.4f} dB | {mean_bic_s:>10.4f} | {'—':>10}")
    print(f"{'Residual Baseline CNN':<28} | {base_params:<10,} | {mean_base_p:>9.4f} dB | {mean_base_s:>10.4f} | {f'+{mean_base_p - mean_bic_p:.4f} dB':>10}")
    print(f"{'Spatial Attention CNN':<28} | {attn_params:<10,} | {mean_attn_p:>9.4f} dB | {mean_attn_s:>10.4f} | {f'+{mean_attn_p - mean_bic_p:.4f} dB':>10}")
    print("-" * 80)
    print(f"Attention vs Baseline Delta: PSNR {mean_attn_p - mean_base_p:+.4f} dB | SSIM {mean_attn_s - mean_base_s:+.4f}")
    print(f"Per-image breakdown: Attention higher in {p_better:.1f}% | lower in {p_worse:.1f}% of images")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
