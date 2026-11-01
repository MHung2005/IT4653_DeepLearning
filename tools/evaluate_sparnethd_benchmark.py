"""Evaluate Bicubic and FaceSwinIR E3 Checkpoint on Frozen 256-Sample Validation Benchmark.

Features:
  - Strictly evaluates on manifest split='val' (strictly forbids split='test').
  - Evaluates 4 presets: track_a, sparnethd_mild, sparnethd_medium, sparnethd_severe.
  - Reproducible deterministic per-sample seeding.
  - Loads E3 EMA checkpoint with strict weight checking and SHA-256 verification.
  - Metric protocol: RGB, crop_border=4, data_range=1.0.
  - Outputs per-sample CSV and summary JSON.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from tqdm import tqdm

from face_sr.config import load_config
from face_sr.data.degrade import bicubic_upsample, load_hr_image
from face_sr.data.manifest import compute_manifest_checksum, load_manifest
from face_sr.eval.benchmark import (
    SPARNETHD_BENCHMARK_PRESETS,
    generate_benchmark_input,
    get_or_create_benchmark_ids,
)
from face_sr.metrics import calculate_psnr, calculate_ssim
from face_sr.models.registry import build_model
from face_sr.train import initialize_from_ema_checkpoint

EXPECTED_E3_SHA256 = "40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323"
EXPECTED_MANIFEST_SHA256 = "f970543de6a055815e41166c13e188d130d694433a02d3d69d2e232b7b9dfe40"


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_benchmark_evaluation(
    checkpoint_path: str | Path = "runs/phase_e3_30k/best.pt",
    manifest_path: str | Path = "data/splits/manifest.csv",
    images_root: str | Path = "data/CelebAMask-HQ/CelebA-HQ-img",
    benchmark_json_path: str | Path = "data/benchmarks/val_sparnethd_256.json",
    output_dir: str | Path = "runs/benchmarks",
    config_path: str | Path = "configs/face_swinir.yaml",
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    batch_eval: bool = True,
) -> Dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    manifest_path = Path(manifest_path)
    images_root = Path(images_root)
    benchmark_json_path = Path(benchmark_json_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("==================================================================")
    print("      SPARNetHD-Style 256 Fixed Validation Benchmark Runner      ")
    print("==================================================================")

    # 1. Manifest and ID Verification
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest_checksum = compute_manifest_checksum(manifest_path)
    print(f" Manifest Path:     {manifest_path}")
    print(f" Manifest SHA-256:  {manifest_checksum}")
    if manifest_checksum != EXPECTED_MANIFEST_SHA256:
        print(f" [WARN] Manifest SHA-256 differs from expected: {EXPECTED_MANIFEST_SHA256}")

    manifest_rows = load_manifest(manifest_path)
    row_by_id = {int(r.image_id): r for r in manifest_rows}

    selected_ids, benchmark_meta = get_or_create_benchmark_ids(
        manifest_path=manifest_path,
        benchmark_json_path=benchmark_json_path,
        seed=42,
        num_samples=256,
    )
    assert len(selected_ids) == 256, f"Expected exactly 256 IDs, got {len(selected_ids)}"

    # Strictly verify all selected IDs are validation split
    non_val_ids = [img_id for img_id in selected_ids if row_by_id[img_id].split != "val"]
    if non_val_ids:
        raise ValueError(f"CRITICAL: Non-validation IDs detected in benchmark pool: {non_val_ids}")
    print(f" Benchmark IDs:     256 validated samples (strictly split='val')")
    print(f" Benchmark JSON:    {benchmark_json_path}")

    # 2. Checkpoint Verification and Model Loading
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    actual_ckpt_sha256 = compute_file_sha256(checkpoint_path)
    print(f" Checkpoint Path:   {checkpoint_path}")
    print(f" Checkpoint SHA:    {actual_ckpt_sha256}")
    assert actual_ckpt_sha256 == EXPECTED_E3_SHA256, (
        f"Checkpoint SHA-256 mismatch! Expected {EXPECTED_E3_SHA256}, got {actual_ckpt_sha256}"
    )

    device = torch.device(device_str)
    print(f" Evaluation Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    cfg = load_config(config_path)
    model = build_model(cfg["model"]).to(device)
    model.eval()

    init_meta = initialize_from_ema_checkpoint(model, checkpoint_path)
    ckpt_step = init_meta.get("source_step")
    print(f" Loaded EMA Model:  Step {ckpt_step} (strict=True)")
    assert ckpt_step == 30000, f"Expected step 30000, got {ckpt_step}"

    # 3. Benchmark Execution across 4 presets
    presets = list(SPARNETHD_BENCHMARK_PRESETS.keys())
    print(f" Presets ({len(presets)}):        {', '.join(presets)}")
    print(f" Total evaluations: {len(selected_ids)} x {len(presets)} = {len(selected_ids) * len(presets)}")
    print("------------------------------------------------------------------")

    csv_rows: List[Dict[str, Any]] = []
    summary_by_preset: Dict[str, Dict[str, Any]] = {}

    for preset_name in presets:
        print(f"\n[Evaluating Preset: {preset_name}]")
        p_bic_list: List[float] = []
        s_bic_list: List[float] = []
        p_e3_list: List[float] = []
        s_e3_list: List[float] = []

        # Process samples
        for img_id in tqdm(selected_ids, desc=f"Preset {preset_name}"):
            row = row_by_id[img_id]
            hr_path = images_root / row.relative_hr_path
            hr = load_hr_image(str(hr_path), target_size=256)  # [3, 256, 256] in [0, 1]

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

            # FaceSwinIR E3 EMA
            lr_batch = lr.unsqueeze(0).to(device)
            with torch.no_grad():
                sr_batch = model(lr_batch).clamp(0.0, 1.0).cpu()
            p_e3, _ = calculate_psnr(sr_batch[0], hr, crop_border=4, data_range=1.0)
            s_e3, _ = calculate_ssim(sr_batch[0], hr, crop_border=4, data_range=1.0)

            p_gain = p_e3 - p_bic
            s_gain = s_e3 - s_bic

            p_bic_list.append(p_bic)
            s_bic_list.append(s_bic)
            p_e3_list.append(p_e3)
            s_e3_list.append(s_e3)

            csv_rows.append({
                "image_id": img_id,
                "relative_hr_path": row.relative_hr_path,
                "split": row.split,
                "preset": preset_name,
                "bicubic_psnr": round(p_bic, 4),
                "bicubic_ssim": round(s_bic, 4),
                "e3_psnr": round(p_e3, 4),
                "e3_ssim": round(s_e3, 4),
                "psnr_gain": round(p_gain, 4),
                "ssim_gain": round(s_gain, 4),
            })

        p_bic_arr = np.array(p_bic_list)
        s_bic_arr = np.array(s_bic_list)
        p_e3_arr = np.array(p_e3_list)
        s_e3_arr = np.array(s_e3_list)
        p_gain_arr = p_e3_arr - p_bic_arr
        s_gain_arr = s_e3_arr - s_bic_arr

        win_psnr = float(np.mean(p_gain_arr > 0.0) * 100.0)
        win_ssim = float(np.mean(s_gain_arr > 0.0) * 100.0)

        preset_summary = {
            "num_samples": len(selected_ids),
            "bicubic_psnr_mean": float(np.mean(p_bic_arr)),
            "bicubic_psnr_std": float(np.std(p_bic_arr)),
            "bicubic_ssim_mean": float(np.mean(s_bic_arr)),
            "bicubic_ssim_std": float(np.std(s_bic_arr)),
            "e3_psnr_mean": float(np.mean(p_e3_arr)),
            "e3_psnr_std": float(np.std(p_e3_arr)),
            "e3_ssim_mean": float(np.mean(s_e3_arr)),
            "e3_ssim_std": float(np.std(s_e3_arr)),
            "psnr_gain_mean": float(np.mean(p_gain_arr)),
            "psnr_gain_median": float(np.median(p_gain_arr)),
            "ssim_gain_mean": float(np.mean(s_gain_arr)),
            "ssim_gain_median": float(np.median(s_gain_arr)),
            "win_rate_psnr_pct": round(win_psnr, 2),
            "win_rate_ssim_pct": round(win_ssim, 2),
        }
        summary_by_preset[preset_name] = preset_summary

        print(
            f"  Bicubic: PSNR={preset_summary['bicubic_psnr_mean']:.4f} dB, "
            f"SSIM={preset_summary['bicubic_ssim_mean']:.4f}"
        )
        print(
            f"  E3 EMA:  PSNR={preset_summary['e3_psnr_mean']:.4f} dB, "
            f"SSIM={preset_summary['e3_ssim_mean']:.4f}"
        )
        print(
            f"  Gain:    ΔPSNR={preset_summary['psnr_gain_mean']:+.4f} dB "
            f"(Win: {preset_summary['win_rate_psnr_pct']}%), "
            f"ΔSSIM={preset_summary['ssim_gain_mean']:+.4f} "
            f"(Win: {preset_summary['win_rate_ssim_pct']}%)"
        )

    # 4. Save CSV and JSON
    csv_path = output_dir / "sparnethd_256_val_comparison.csv"
    summary_path = output_dir / "sparnethd_256_val_summary.json"

    fieldnames = [
        "image_id", "relative_hr_path", "split", "preset",
        "bicubic_psnr", "bicubic_ssim", "e3_psnr", "e3_ssim",
        "psnr_gain", "ssim_gain",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    summary_doc = {
        "benchmark_metadata": {
            "title": "SPARNetHD-Style 256 Fixed Validation Benchmark Baseline (E3)",
            "benchmark_file": str(benchmark_json_path),
            "num_samples": 256,
            "manifest_split": "val",
            "seed": 42,
            "selection_formula": "SHA-256(manifest_checksum + seed + image_id) ranking over split='val'",
            "manifest_checksum": manifest_checksum,
            "metric_protocol": {
                "color_space": "RGB",
                "crop_border": 4,
                "data_range": 1.0,
                "note": "Per Section 8.1 / Milestone D protocol; test split strictly excluded",
            },
            "evaluated_model": {
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": actual_ckpt_sha256,
                "checkpoint_step": ckpt_step,
                "weights": "ema_state_dict (strict=True)",
            },
            "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
        },
        "presets_summary": summary_by_preset,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_doc, f, indent=2)

    print("\n==================================================================")
    print(f" Evaluation Completed Successfully!")
    print(f" Per-sample CSV: {csv_path}")
    print(f" Summary JSON:   {summary_path}")
    print("==================================================================")
    return summary_doc


def main():
    parser = argparse.ArgumentParser(description="Evaluate 256-sample fixed benchmark on E3 checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="runs/phase_e3_30k/best.pt")
    parser.add_argument("--manifest", type=str, default="data/splits/manifest.csv")
    parser.add_argument("--images-root", type=str, default="data/CelebAMask-HQ/CelebA-HQ-img")
    parser.add_argument("--benchmark-json", type=str, default="data/benchmarks/val_sparnethd_256.json")
    parser.add_argument("--output-dir", type=str, default="runs/benchmarks")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    run_benchmark_evaluation(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        images_root=args.images_root,
        benchmark_json_path=args.benchmark_json,
        output_dir=args.output_dir,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
