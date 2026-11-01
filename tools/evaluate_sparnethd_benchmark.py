"""Evaluate Bicubic and Face-SR Checkpoints on Frozen 256-Sample Validation Benchmark.

Features:
  - Strictly evaluates on manifest split='val' (strictly forbids split='test').
  - Evaluates 4 presets: track_a, sparnethd_mild, sparnethd_medium, sparnethd_severe.
  - Reproducible deterministic per-sample seeding.
  - Model-agnostic evaluation: supports E3, fine-tune pilots, or any checkpoint.
  - Strictly validates frozen 256 benchmark definition against manifest and halts on discrepancy.
  - Supports paired comparison (baseline vs candidate) with deltas and win rates.
  - Supports saving fixed deterministic visual comparisons (model-agnostic ID selection).
  - Metric protocol: RGB, crop_border=4, data_range=1.0.
  - Outputs per-sample CSV and summary JSON with complete provenance.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from tqdm import tqdm

from face_sr.config import load_config
from face_sr.data.degrade import bicubic_upsample, load_hr_image
from face_sr.data.manifest import compute_manifest_checksum, load_manifest
from face_sr.eval.benchmark import (
    SPARNETHD_BENCHMARK_PRESETS,
    generate_benchmark_input,
    load_and_validate_frozen_benchmark,
)
from face_sr.metrics import calculate_psnr, calculate_ssim
from face_sr.models.registry import build_model


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_eval_model(
    checkpoint_path: Path,
    config_path: Path,
    device: torch.device,
    weights_mode: str = "ema",
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load model and checkpoint weights with strict checking."""
    cfg = load_config(config_path)
    model = build_model(cfg["model"]).to(device)
    model.eval()

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if weights_mode == "ema":
        if "ema_state_dict" not in ckpt:
            raise KeyError(f"Checkpoint {checkpoint_path} has no 'ema_state_dict'!")
        model.load_state_dict(ckpt["ema_state_dict"], strict=True)
        mode_desc = "ema_state_dict (strict=True)"
    elif weights_mode == "raw":
        if "model_state_dict" not in ckpt:
            raise KeyError(f"Checkpoint {checkpoint_path} has no 'model_state_dict'!")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        mode_desc = "model_state_dict (strict=True)"
    else:
        raise ValueError(f"Unknown weights_mode: {weights_mode}. Must be 'ema' or 'raw'.")

    meta = {
        "step": ckpt.get("step"),
        "val_psnr": ckpt.get("val_psnr"),
        "val_ssim": ckpt.get("val_ssim"),
        "manifest_checksum": ckpt.get("manifest_checksum"),
        "weights_mode": mode_desc,
    }
    return model, meta


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Convert tensor [3, H, W] in [0, 1] to PIL Image."""
    arr = (t.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def render_comparison_strip(
    panels: List[Tuple[str, Image.Image, Optional[str]]],
) -> Image.Image:
    """Render a horizontal strip of labeled images.

    panels: list of (title, PIL Image, subtitle/metrics)
    """
    panel_w, panel_h = panels[0][1].size
    header_h = 36
    footer_h = 36
    total_h = panel_h + header_h + footer_h
    total_w = panel_w * len(panels)

    canvas = Image.new("RGB", (total_w, total_h), color=(20, 24, 30))
    draw = ImageDraw.Draw(canvas)

    for i, (title, img, sub) in enumerate(panels):
        x_offset = i * panel_w
        canvas.paste(img, (x_offset, header_h))
        # Draw header
        draw.text((x_offset + 8, 8), title, fill=(240, 240, 240))
        # Draw footer
        if sub:
            draw.text((x_offset + 8, header_h + panel_h + 8), sub, fill=(180, 210, 240))

    return canvas


def run_benchmark_evaluation(
    checkpoint_path: str | Path,
    baseline_checkpoint_path: Optional[str | Path] = None,
    manifest_path: str | Path = "data/splits/manifest.csv",
    images_root: str | Path = "data/CelebAMask-HQ/CelebA-HQ-img",
    benchmark_json_path: str | Path = "data/benchmarks/val_sparnethd_256.json",
    output_dir: str | Path = "runs/benchmarks",
    config_path: str | Path = "configs/face_swinir.yaml",
    baseline_config_path: Optional[str | Path] = None,
    model_name: str = "model",
    baseline_name: str = "e3",
    expected_sha256: Optional[str] = None,
    expected_baseline_sha256: Optional[str] = None,
    expected_manifest_sha256: Optional[str] = "f970543de6a055815e41166c13e188d130d694433a02d3d69d2e232b7b9dfe40",
    weights_mode: str = "ema",
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    num_visual_samples: int = 4,
) -> Dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    baseline_checkpoint_path = Path(baseline_checkpoint_path) if baseline_checkpoint_path else None
    manifest_path = Path(manifest_path)
    images_root = Path(images_root)
    benchmark_json_path = Path(benchmark_json_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("==================================================================")
    print("      SPARNetHD-Style 256 Fixed Validation Benchmark Runner      ")
    print("==================================================================")

    # 1. Manifest and Frozen Benchmark Verification
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest_checksum = compute_manifest_checksum(manifest_path)
    print(f" Manifest Path:     {manifest_path}")
    print(f" Manifest SHA-256:  {manifest_checksum}")
    if expected_manifest_sha256 and manifest_checksum != expected_manifest_sha256:
        raise ValueError(
            f"Manifest SHA-256 mismatch! Expected {expected_manifest_sha256}, got {manifest_checksum}"
        )

    manifest_rows = load_manifest(manifest_path)
    row_by_id = {int(r.image_id): r for r in manifest_rows}

    # Strictly validate frozen benchmark definition; never regenerate
    selected_ids, benchmark_meta = load_and_validate_frozen_benchmark(
        benchmark_json_path=benchmark_json_path,
        manifest_path=manifest_path,
        expected_seed=42,
        expected_num_samples=256,
        expected_split="val",
    )
    print(f" Benchmark IDs:     256 validated samples (strictly split='val')")
    print(f" Benchmark JSON:    {benchmark_json_path}")

    # 2. Checkpoint Verification and Loading
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    cand_sha256 = compute_file_sha256(checkpoint_path)
    print(f" [{model_name}] Checkpoint Path: {checkpoint_path}")
    print(f" [{model_name}] Checkpoint SHA:  {cand_sha256}")
    if expected_sha256 and cand_sha256 != expected_sha256:
        raise ValueError(f"Candidate SHA-256 mismatch! Expected {expected_sha256}, got {cand_sha256}")

    device = torch.device(device_str)
    print(f" Evaluation Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    cand_model, cand_meta = load_eval_model(
        checkpoint_path=checkpoint_path,
        config_path=Path(config_path),
        device=device,
        weights_mode=weights_mode,
    )
    print(f" [{model_name}] Loaded Step {cand_meta['step']} ({cand_meta['weights_mode']})")

    base_model = None
    base_meta = None
    base_sha256 = None
    if baseline_checkpoint_path is not None:
        if not baseline_checkpoint_path.is_file():
            raise FileNotFoundError(f"Baseline checkpoint not found: {baseline_checkpoint_path}")
        base_sha256 = compute_file_sha256(baseline_checkpoint_path)
        print(f" [{baseline_name}] Checkpoint Path: {baseline_checkpoint_path}")
        print(f" [{baseline_name}] Checkpoint SHA:  {base_sha256}")
        if expected_baseline_sha256 and base_sha256 != expected_baseline_sha256:
            raise ValueError(f"Baseline SHA-256 mismatch! Expected {expected_baseline_sha256}, got {base_sha256}")

        base_cfg_path = Path(baseline_config_path) if baseline_config_path else Path("configs/face_swinir.yaml")
        base_model, base_meta = load_eval_model(
            checkpoint_path=baseline_checkpoint_path,
            config_path=base_cfg_path,
            device=device,
            weights_mode=weights_mode,
        )
        print(f" [{baseline_name}] Loaded Step {base_meta['step']} ({base_meta['weights_mode']})")

    # 3. Benchmark Execution across 4 Presets
    presets = list(SPARNETHD_BENCHMARK_PRESETS.keys())
    print(f" Presets ({len(presets)}):        {', '.join(presets)}")
    print(f" Total evaluations: {len(selected_ids)} x {len(presets)} = {len(selected_ids) * len(presets)}")
    print("------------------------------------------------------------------")

    # Fixed sample IDs for visual comparison: model-agnostic (first N from frozen benchmark list)
    visual_sample_ids = set(selected_ids[:num_visual_samples])
    vis_dir = output_dir / "visual_comparisons"
    vis_dir.mkdir(parents=True, exist_ok=True)

    csv_rows: List[Dict[str, Any]] = []
    summary_by_preset: Dict[str, Dict[str, Any]] = {}

    for preset_name in presets:
        print(f"\n[Evaluating Preset: {preset_name}]")
        p_bic_list, s_bic_list = [], []
        p_cand_list, s_cand_list = [], []
        p_base_list, s_base_list = [], []

        for img_id in tqdm(selected_ids, desc=f"Preset {preset_name}"):
            row = row_by_id[img_id]
            hr_path = images_root / row.relative_hr_path
            hr = load_hr_image(str(hr_path), target_size=256)

            lr = generate_benchmark_input(
                hr=hr,
                image_id=img_id,
                preset_name=preset_name,
                benchmark_seed=42,
                lr_size=64,
            )

            # Bicubic baseline
            bicubic_sr = bicubic_upsample(lr, hr_size=256)
            p_bic, _ = calculate_psnr(bicubic_sr, hr, crop_border=4, data_range=1.0)
            s_bic, _ = calculate_ssim(bicubic_sr, hr, crop_border=4, data_range=1.0)

            # Candidate Model
            lr_batch = lr.unsqueeze(0).to(device)
            with torch.no_grad():
                sr_cand = cand_model(lr_batch).clamp(0.0, 1.0).cpu()[0]
            p_cand, _ = calculate_psnr(sr_cand, hr, crop_border=4, data_range=1.0)
            s_cand, _ = calculate_ssim(sr_cand, hr, crop_border=4, data_range=1.0)

            # Baseline Model (if present)
            sr_base = None
            p_base, s_base = None, None
            if base_model is not None:
                with torch.no_grad():
                    sr_base = base_model(lr_batch).clamp(0.0, 1.0).cpu()[0]
                p_base, _ = calculate_psnr(sr_base, hr, crop_border=4, data_range=1.0)
                s_base, _ = calculate_ssim(sr_base, hr, crop_border=4, data_range=1.0)
                p_base_list.append(p_base)
                s_base_list.append(s_base)

            p_bic_list.append(p_bic)
            s_bic_list.append(s_bic)
            p_cand_list.append(p_cand)
            s_cand_list.append(s_cand)

            row_data: Dict[str, Any] = {
                "image_id": img_id,
                "relative_hr_path": row.relative_hr_path,
                "split": row.split,
                "preset": preset_name,
                "bicubic_psnr": round(p_bic, 4),
                "bicubic_ssim": round(s_bic, 4),
                f"{model_name}_psnr": round(p_cand, 4),
                f"{model_name}_ssim": round(s_cand, 4),
                f"{model_name}_gain_psnr": round(p_cand - p_bic, 4),
                f"{model_name}_gain_ssim": round(s_cand - s_bic, 4),
            }

            if base_model is not None:
                row_data[f"{baseline_name}_psnr"] = round(p_base, 4)
                row_data[f"{baseline_name}_ssim"] = round(s_base, 4)
                row_data["delta_psnr_vs_baseline"] = round(p_cand - p_base, 4)
                row_data["delta_ssim_vs_baseline"] = round(s_cand - s_base, 4)

            csv_rows.append(row_data)

            # Render visual comparison if this ID is in fixed visual samples
            if img_id in visual_sample_ids:
                panels = [
                    ("Ground Truth HR", tensor_to_pil(hr), "256x256"),
                    ("LR Input", tensor_to_pil(bicubic_upsample(lr, 256)), f"{preset_name} (64x64)"),
                    ("Bicubic", tensor_to_pil(bicubic_sr), f"{p_bic:.2f}dB / {s_bic:.4f}"),
                ]
                if sr_base is not None:
                    panels.append((
                        f"Baseline ({baseline_name})",
                        tensor_to_pil(sr_base),
                        f"{p_base:.2f}dB / {s_base:.4f}",
                    ))
                panels.append((
                    f"Candidate ({model_name})",
                    tensor_to_pil(sr_cand),
                    f"{p_cand:.2f}dB / {s_cand:.4f}",
                ))
                strip = render_comparison_strip(panels)
                strip_filename = f"val_{img_id:05d}_{preset_name}.png"
                strip.save(vis_dir / strip_filename)

        # Aggregate Statistics
        p_bic_arr = np.array(p_bic_list)
        s_bic_arr = np.array(s_bic_list)
        p_cand_arr = np.array(p_cand_list)
        s_cand_arr = np.array(s_cand_list)

        cand_p_gain = p_cand_arr - p_bic_arr
        cand_s_gain = s_cand_arr - s_bic_arr

        preset_summary: Dict[str, Any] = {
            "num_samples": len(selected_ids),
            "bicubic_psnr_mean": float(np.mean(p_bic_arr)),
            "bicubic_psnr_std": float(np.std(p_bic_arr)),
            "bicubic_ssim_mean": float(np.mean(s_bic_arr)),
            "bicubic_ssim_std": float(np.std(s_bic_arr)),
            f"{model_name}_psnr_mean": float(np.mean(p_cand_arr)),
            f"{model_name}_psnr_std": float(np.std(p_cand_arr)),
            f"{model_name}_ssim_mean": float(np.mean(s_cand_arr)),
            f"{model_name}_ssim_std": float(np.std(s_cand_arr)),
            f"{model_name}_psnr_gain_mean": float(np.mean(cand_p_gain)),
            f"{model_name}_psnr_gain_median": float(np.median(cand_p_gain)),
            f"{model_name}_ssim_gain_mean": float(np.mean(cand_s_gain)),
            f"{model_name}_ssim_gain_median": float(np.median(cand_s_gain)),
            f"{model_name}_win_rate_psnr_pct": round(float(np.mean(cand_p_gain > 0.0) * 100.0), 2),
            f"{model_name}_win_rate_ssim_pct": round(float(np.mean(cand_s_gain > 0.0) * 100.0), 2),
        }

        if base_model is not None:
            p_base_arr = np.array(p_base_list)
            s_base_arr = np.array(s_base_list)
            base_p_gain = p_base_arr - p_bic_arr
            base_s_gain = s_base_arr - s_bic_arr
            delta_p = p_cand_arr - p_base_arr
            delta_s = s_cand_arr - s_base_arr

            preset_summary.update({
                f"{baseline_name}_psnr_mean": float(np.mean(p_base_arr)),
                f"{baseline_name}_psnr_std": float(np.std(p_base_arr)),
                f"{baseline_name}_ssim_mean": float(np.mean(s_base_arr)),
                f"{baseline_name}_ssim_std": float(np.std(s_base_arr)),
                f"{baseline_name}_psnr_gain_mean": float(np.mean(base_p_gain)),
                f"{baseline_name}_ssim_gain_mean": float(np.mean(base_s_gain)),
                f"delta_psnr_mean": float(np.mean(delta_p)),
                f"delta_psnr_median": float(np.median(delta_p)),
                f"delta_ssim_mean": float(np.mean(delta_s)),
                f"delta_ssim_median": float(np.median(delta_s)),
                f"cand_vs_base_win_rate_psnr_pct": round(float(np.mean(delta_p > 0.0) * 100.0), 2),
                f"cand_vs_base_win_rate_ssim_pct": round(float(np.mean(delta_s > 0.0) * 100.0), 2),
            })

            print(
                f"  {baseline_name.upper()} EMA: PSNR={preset_summary[f'{baseline_name}_psnr_mean']:.4f} dB, "
                f"SSIM={preset_summary[f'{baseline_name}_ssim_mean']:.4f}"
            )
            print(
                f"  {model_name.upper()} EMA:    PSNR={preset_summary[f'{model_name}_psnr_mean']:.4f} dB, "
                f"SSIM={preset_summary[f'{model_name}_ssim_mean']:.4f}"
            )
            print(
                f"  Δ({model_name} - {baseline_name}): ΔPSNR={preset_summary['delta_psnr_mean']:+.4f} dB "
                f"(Win: {preset_summary['cand_vs_base_win_rate_psnr_pct']}%), "
                f"ΔSSIM={preset_summary['delta_ssim_mean']:+.4f} "
                f"(Win: {preset_summary['cand_vs_base_win_rate_ssim_pct']}%)"
            )
        else:
            print(
                f"  Bicubic: PSNR={preset_summary['bicubic_psnr_mean']:.4f} dB, "
                f"SSIM={preset_summary['bicubic_ssim_mean']:.4f}"
            )
            print(
                f"  {model_name.upper()} EMA: PSNR={preset_summary[f'{model_name}_psnr_mean']:.4f} dB, "
                f"SSIM={preset_summary[f'{model_name}_ssim_mean']:.4f}"
            )
            print(
                f"  Gain:    ΔPSNR={preset_summary[f'{model_name}_psnr_gain_mean']:+.4f} dB "
                f"(Win: {preset_summary[f'{model_name}_win_rate_psnr_pct']}%), "
                f"ΔSSIM={preset_summary[f'{model_name}_ssim_gain_mean']:+.4f} "
                f"(Win: {preset_summary[f'{model_name}_win_rate_ssim_pct']}%)"
            )

        summary_by_preset[preset_name] = preset_summary

    # 4. Save CSV and JSON
    csv_filename = "sparnethd_256_val_comparison.csv"
    summary_filename = "sparnethd_256_val_summary.json"
    if base_model is not None:
        csv_filename = "sparnethd_256_val_paired_comparison.csv"
        summary_filename = "sparnethd_256_val_paired_summary.json"

    csv_path = output_dir / csv_filename
    summary_path = output_dir / summary_filename

    fieldnames = list(csv_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    summary_doc: Dict[str, Any] = {
        "benchmark_metadata": {
            "title": f"SPARNetHD-Style 256 Fixed Validation Benchmark ({model_name}" + (f" vs {baseline_name})" if base_model else ")"),
            "benchmark_file": str(benchmark_json_path),
            "num_samples": 256,
            "manifest_split": "val",
            "seed": 42,
            "manifest_checksum": manifest_checksum,
            "metric_protocol": {
                "color_space": "RGB",
                "crop_border": 4,
                "data_range": 1.0,
                "note": "Per Section 8.1 / Milestone D protocol; test split strictly excluded",
            },
            "evaluated_model": {
                "name": model_name,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": cand_sha256,
                "checkpoint_step": cand_meta["step"],
                "weights_mode": cand_meta["weights_mode"],
            },
            "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
        },
        "presets_summary": summary_by_preset,
    }

    if base_model is not None:
        summary_doc["benchmark_metadata"]["baseline_model"] = {
            "name": baseline_name,
            "checkpoint": str(baseline_checkpoint_path),
            "checkpoint_sha256": base_sha256,
            "checkpoint_step": base_meta["step"],
            "weights_mode": base_meta["weights_mode"],
        }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_doc, f, indent=2)

    print("\n==================================================================")
    print(f" Evaluation Completed Successfully!")
    print(f" Per-sample CSV:     {csv_path}")
    print(f" Summary JSON:       {summary_path}")
    print(f" Visual Comparisons: {vis_dir} ({num_visual_samples * len(presets)} images saved)")
    print("==================================================================")
    return summary_doc


def main():
    parser = argparse.ArgumentParser(description="Evaluate model checkpoints on 256-sample fixed benchmark.")
    parser.add_argument("--checkpoint", type=str, default="runs/phase_e3_30k/best.pt", help="Path to checkpoint.")
    parser.add_argument("--baseline-checkpoint", type=str, default=None, help="Optional path to baseline checkpoint for paired comparison.")
    parser.add_argument("--manifest", type=str, default="data/splits/manifest.csv")
    parser.add_argument("--images-root", type=str, default="data/CelebAMask-HQ/CelebA-HQ-img")
    parser.add_argument("--benchmark-json", type=str, default="data/benchmarks/val_sparnethd_256.json")
    parser.add_argument("--output-dir", type=str, default="runs/benchmarks")
    parser.add_argument("--config", type=str, default="configs/face_swinir.yaml")
    parser.add_argument("--baseline-config", type=str, default="configs/face_swinir.yaml")
    parser.add_argument("--model-name", type=str, default="model")
    parser.add_argument("--baseline-name", type=str, default="e3")
    parser.add_argument("--expected-sha256", type=str, default=None)
    parser.add_argument("--expected-baseline-sha256", type=str, default=None)
    parser.add_argument("--weights-mode", type=str, default="ema", choices=["ema", "raw"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-visual-samples", type=int, default=4)
    args = parser.parse_args()

    run_benchmark_evaluation(
        checkpoint_path=args.checkpoint,
        baseline_checkpoint_path=args.baseline_checkpoint,
        manifest_path=args.manifest,
        images_root=args.images_root,
        benchmark_json_path=args.benchmark_json,
        output_dir=args.output_dir,
        config_path=args.config,
        baseline_config_path=args.baseline_config,
        model_name=args.model_name,
        baseline_name=args.baseline_name,
        expected_sha256=args.expected_sha256,
        expected_baseline_sha256=args.expected_baseline_sha256,
        weights_mode=args.weights_mode,
        device_str=args.device,
        num_visual_samples=args.num_visual_samples,
    )


if __name__ == "__main__":
    main()
