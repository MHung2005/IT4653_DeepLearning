"""Track B Phase B2: Zero-shot validation gate on frozen val256_{mild,medium,severe} tiers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from face_sr.degradation import runtime_versions
from face_sr.evaluation import RGB_CROP_BORDER, evaluate_sample, rgb_image
from face_sr.metrics import LPIPSMetric, make_lpips_metric
from face_sr.pairs import FacePairs
from tools.b1_calibration_and_profile import (
    ARCH_DEFAULTS,
    compute_model_state_hashes,
    load_track_a_model,
    sha256_file,
)
from tools.build_track_b_pairs import BENCHMARK_SEEDS, verify_frozen_subset
from tools.make_comparison_grid import (
    GAP,
    PADDING,
    TILE_SIZE,
    _format_metrics,
    _load_metrics,
    _open_rgb_512,
)


VAL_TIERS: tuple[str, ...] = ("val256_mild", "val256_medium", "val256_severe")
TIER_SUFFIXES: dict[str, str] = {
    "val256_mild": "mild",
    "val256_medium": "medium",
    "val256_severe": "severe",
}
ALL_METHODS: tuple[str, ...] = ("bicubic", "sparnet", "hifacegan", "psfrgan")
TRAINABLE_ARCHS: tuple[str, ...] = ("sparnet", "hifacegan", "psfrgan")

DEFAULT_EXPECTED_COUNT = 256
VIS_SEED_TAG = "track_b_b2_vis:2026"
VIS_NUM_IDS = 2

B3_TOTAL_STEPS = 25_000
B3_VAL_INTERVAL = 1_000
B3_NUM_PERIODIC_EVALS = B3_TOTAL_STEPS // B3_VAL_INTERVAL

# Modal serverless GPU compute-only base rates (USD/hour); CPU/RAM container overhead excluded.
MODAL_GPU_RATES_USD_PER_HOUR: dict[str, float] = {
    "T4": 0.59,
    "L4": 0.80,
}


def _assert_val_only(name_or_path: str | Path, split: str = "val") -> None:
    text = str(name_or_path).lower()
    if "test" in text or split.lower() != "val":
        raise ValueError(
            f"Phase B2 is strictly validation-only; forbidden test/non-val reference: {name_or_path} (split={split})"
        )


def select_deterministic_val_vis_ids(
    benchmark_json: Path,
    count: int = VIS_NUM_IDS,
    seed_tag: str = VIS_SEED_TAG,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Deterministically select `count` canonical val IDs by lowest SHA-256 rank."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    _assert_val_only(benchmark_json.name, split="val")
    payload = json.loads(benchmark_json.read_text(encoding="utf-8"))
    if payload.get("split") != "val":
        raise ValueError(f"Expected split='val' in {benchmark_json}, got {payload.get('split')}")
    ids = list(payload.get("ids") or [])
    if len(ids) < count or len(ids) != len(set(ids)):
        raise ValueError(f"Expected >= {count} unique val IDs in {benchmark_json}, got {len(ids)}")

    ranked = sorted(
        (
            {
                "id": canonical_id,
                "sha256": hashlib.sha256(f"{seed_tag}:{canonical_id}".encode("utf-8")).hexdigest(),
            }
            for canonical_id in ids
        ),
        key=lambda item: (item["sha256"], item["id"]),
    )
    selected_top = [
        {"rank": idx, "id": entry["id"], "sha256": entry["sha256"]}
        for idx, entry in enumerate(ranked[:count], start=1)
    ]
    result = {
        "seed_tag": seed_tag,
        "selection_method": "lowest_sha256_rank",
        "source_benchmark_json": str(benchmark_json),
        "source_benchmark_sha256": sha256_file(benchmark_json),
        "split": "val",
        "total_candidates": len(ids),
        "count": count,
        "ids": [item["id"] for item in selected_top],
        "ranked_top": selected_top,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def verify_val_only_benchmarks(
    benchmarks_root: Path,
    *,
    index_json: Path | None = None,
    val_benchmark_json: Path | None = None,
    expected_count: int = DEFAULT_EXPECTED_COUNT,
    workers: int = 4,
) -> dict[str, Any]:
    """Verify the three frozen val256_{mild,medium,severe} directories without touching test_*."""
    _assert_val_only(benchmarks_root, split="val")
    resolved_index = index_json or (benchmarks_root / "b1_benchmarks_index.json")
    if not resolved_index.is_file():
        raise FileNotFoundError(f"Missing frozen benchmarks index: {resolved_index}")

    index_sha = sha256_file(resolved_index)
    index_payload = json.loads(resolved_index.read_text(encoding="utf-8"))
    benchmarks_map = index_payload.get("benchmarks") or {}

    expected_selected_ids: list[str] | None = None
    val_json_sha: str | None = None
    expected_manifest_sha: str | None = None
    if val_benchmark_json is not None:
        _assert_val_only(val_benchmark_json.name, split="val")
        val_payload = json.loads(val_benchmark_json.read_text(encoding="utf-8"))
        if val_payload.get("split") != "val":
            raise ValueError(f"Expected val split in {val_benchmark_json}")
        expected_selected_ids = list(val_payload["ids"])
        if len(expected_selected_ids) != expected_count:
            raise ValueError(
                f"Expected {expected_count} IDs in {val_benchmark_json}, got {len(expected_selected_ids)}"
            )
        val_json_sha = sha256_file(val_benchmark_json)
        expected_manifest_sha = val_payload.get("manifest_sha256")

    verified_tiers: dict[str, Any] = {}
    for tier_name in VAL_TIERS:
        _assert_val_only(tier_name, split="val")
        if tier_name not in benchmarks_map:
            raise KeyError(f"Frozen benchmark index missing {tier_name}")
        bench_dir = benchmarks_root / tier_name
        suffix = TIER_SUFFIXES[tier_name]
        entry = benchmarks_map[tier_name]
        tier_verif = verify_frozen_subset(
            name=tier_name,
            bench_dir=bench_dir,
            index_entry=entry,
            expected_count=expected_count,
            expected_splits=["val"],
            expected_manifest_sha=expected_manifest_sha,
            expected_selected_ids=expected_selected_ids,
            expected_tiers=[suffix] * expected_count,
            expected_base_seed=BENCHMARK_SEEDS[("val", suffix)],
            expected_epoch=0,
            workers=workers,
        )
        verified_tiers[tier_name] = tier_verif

    return {
        "benchmarks_root": str(benchmarks_root),
        "b1_benchmarks_index_path": str(resolved_index),
        "b1_benchmarks_index_sha256": index_sha,
        "val_benchmark_json": str(val_benchmark_json) if val_benchmark_json else None,
        "val_benchmark_json_sha256": val_json_sha,
        "expected_count_per_tier": expected_count,
        "tiers": verified_tiers,
        "test_touched": False,
    }


def evaluate_single_val_tier(
    *,
    tier_name: str,
    bench_dir: Path,
    method: str,
    model: torch.nn.Module | None,
    lpips_metric: LPIPSMetric,
    device: torch.device,
    output_csv: Path,
    vis_samples_dir: Path | None,
    vis_ids: set[str],
    expected_count: int = DEFAULT_EXPECTED_COUNT,
    workers: int = 2,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one frozen val256 tier with Track A identical range, clamp, metrics & timing."""
    _assert_val_only(tier_name, split="val")
    _assert_val_only(bench_dir, split="val")

    dataset = FacePairs(bench_dir, split="val")
    if len(dataset) != expected_count:
        raise ValueError(
            f"{tier_name}: expected exact count {expected_count}, got {len(dataset)}"
        )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )

    if model is not None:
        if model.training:
            raise AssertionError(f"Model {method} must be in eval() mode during validation")

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    rows: list[dict[str, Any]] = []
    infer_ms_list: list[float] = []
    metric_ms_list: list[float] = []
    saved_vis_ids: set[str] = set()

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_t0 = time.perf_counter()

    with torch.inference_mode():
        for sample in loader:
            sample_id = str(sample["id"][0])
            scored = evaluate_sample(
                sample["lr"][0], sample["hr"][0], model=model, device=device,
                sample_id=f"{tier_name} {sample_id}", lpips_metric=lpips_metric,
                non_blocking=True,
            )
            infer_ms_list.append(scored.inference_ms)
            metric_ms_list.append(scored.metric_ms)
            rows.append({"id": sample_id, **scored.metrics})

            if vis_samples_dir is not None and sample_id in vis_ids:
                vis_samples_dir.mkdir(parents=True, exist_ok=True)
                stem = sample_id.replace(":", "__")
                rgb_image(scored.prediction).save(vis_samples_dir / f"{stem}.png")
                saved_vis_ids.add(sample_id)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_seconds = time.perf_counter() - wall_t0

    if len(rows) != expected_count:
        raise ValueError(f"{tier_name}: evaluated {len(rows)} samples != {expected_count}")
    if vis_samples_dir is not None and vis_ids and saved_vis_ids != vis_ids:
        raise ValueError(
            f"{tier_name}: missing visual sample IDs {sorted(vis_ids - saved_vis_ids)}"
        )

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 4)
        if device.type == "cuda"
        else 0.0
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "psnr_rgb", "ssim_rgb", "lpips"))
        writer.writeheader()
        writer.writerows(rows)

    infer_seconds = sum(infer_ms_list) / 1000.0
    metric_seconds = sum(metric_ms_list) / 1000.0
    psnr_vals = [float(r["psnr_rgb"]) for r in rows]
    ssim_vals = [float(r["ssim_rgb"]) for r in rows]
    lpips_vals = [float(r["lpips"]) for r in rows]

    tier_summary = {
        "tier": TIER_SUFFIXES[tier_name],
        "benchmark_name": tier_name,
        "split": "val",
        "count": len(rows),
        "all_metrics_finite": True,
        "psnr_rgb_mean": statistics.mean(psnr_vals),
        "psnr_rgb_std": statistics.stdev(psnr_vals) if len(psnr_vals) > 1 else 0.0,
        "ssim_rgb_mean": statistics.mean(ssim_vals),
        "ssim_rgb_std": statistics.stdev(ssim_vals) if len(ssim_vals) > 1 else 0.0,
        "lpips_mean": statistics.mean(lpips_vals),
        "lpips_std": statistics.stdev(lpips_vals) if len(lpips_vals) > 1 else 0.0,
        "inference_seconds": round(infer_seconds, 4),
        "metric_seconds": round(metric_seconds, 4),
        "wall_seconds": round(wall_seconds, 4),
        "inference_ms_mean": round(statistics.mean(infer_ms_list), 4),
        "inference_ms_median": round(statistics.median(infer_ms_list), 4),
        "metric_ms_mean": round(statistics.mean(metric_ms_list), 4),
        "eval_peak_vram_gb": peak_vram_gb,
        "csv_path": str(output_csv),
        "csv_sha256": sha256_file(output_csv),
    }
    return tier_summary, rows


def summarize_three_tiers(per_tier: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute unweighted macro mean across val256_{mild,medium,severe}."""
    if tuple(sorted(per_tier.keys())) != tuple(sorted(VAL_TIERS)):
        raise ValueError(f"Expected exact tiers {VAL_TIERS}, got {tuple(per_tier.keys())}")
    for tier_name in VAL_TIERS:
        t = per_tier[tier_name]
        for key in ("psnr_rgb_mean", "ssim_rgb_mean", "lpips_mean"):
            if not math.isfinite(float(t[key])):
                raise FloatingPointError(f"Non-finite tier mean in {tier_name}.{key}: {t[key]}")

    macro_psnr = statistics.mean(float(per_tier[t]["psnr_rgb_mean"]) for t in VAL_TIERS)
    macro_ssim = statistics.mean(float(per_tier[t]["ssim_rgb_mean"]) for t in VAL_TIERS)
    macro_lpips = statistics.mean(float(per_tier[t]["lpips_mean"]) for t in VAL_TIERS)
    return {
        "weighting": "unweighted_equal_3_tiers",
        "tiers_included": list(VAL_TIERS),
        "total_images": sum(int(per_tier[t]["count"]) for t in VAL_TIERS),
        "psnr_rgb_mean": macro_psnr,
        "ssim_rgb_mean": macro_ssim,
        "lpips_mean": macro_lpips,
        "selection_metric": "macro_mean_lpips",
        "selection_direction": "lower_is_better",
        "selection_score": macro_lpips,
    }


def _gpu_type_from_name(device_name: str) -> str | None:
    upper = device_name.upper()
    if "L4" in upper:
        return "L4"
    if "T4" in upper:
        return "T4"
    return None


def estimate_b3_cost(
    *,
    method: str,
    device_name: str,
    val_eval_wall_seconds: float,
    val_eval_infer_seconds: float,
    val_eval_metric_seconds: float,
    b1_probe_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project per-1,000-step validation and 25,000-step B3 schedule runtime & compute cost."""
    gpu_key = _gpu_type_from_name(device_name)
    hourly_usd = MODAL_GPU_RATES_USD_PER_HOUR.get(gpu_key or "")

    per_eval_hours = val_eval_wall_seconds / 3600.0
    periodic_evals_sec = val_eval_wall_seconds * B3_NUM_PERIODIC_EVALS
    periodic_evals_hours = periodic_evals_sec / 3600.0
    including_step0_sec = val_eval_wall_seconds * (B3_NUM_PERIODIC_EVALS + 1)
    including_step0_hours = including_step0_sec / 3600.0

    val_per_eval_usd = None if hourly_usd is None else round(per_eval_hours * hourly_usd, 4)
    val_25_evals_usd = None if hourly_usd is None else round(periodic_evals_hours * hourly_usd, 4)

    probe_sec_per_step: float | None = None
    probe_gpu: str | None = None
    if b1_probe_report is not None and method in TRAINABLE_ARCHS:
        probes = b1_probe_report.get("probes") or {}
        if method == "hifacegan":
            entry = probes.get("hifacegan_l4") or probes.get("hifacegan_t4")
        else:
            entry = probes.get(f"{method}_t4")
        if entry:
            probe_sec_per_step = float(entry["sec_per_step_mean_steady"])
            probe_gpu = str(entry.get("device"))

    train_25k_hours: float | None = None
    train_note: str | None = None
    same_gpu_train_and_val = False
    if probe_sec_per_step is not None:
        train_25k_sec = probe_sec_per_step * B3_TOTAL_STEPS
        train_25k_hours = train_25k_sec / 3600.0
        same_gpu_train_and_val = _gpu_type_from_name(probe_gpu or "") == gpu_key
        if same_gpu_train_and_val:
            train_note = f"Measured B1.2 steady sec/step ({probe_sec_per_step}s) on {probe_gpu}"
        else:
            train_note = (
                f"Reference B1.2 T4 steady sec/step ({probe_sec_per_step}s on {probe_gpu}) "
                f"is a conservative slower-GPU bound for {gpu_key or device_name} B3 training"
            )

    total_b3_hours_same_gpu = (
        None
        if (train_25k_hours is None or not same_gpu_train_and_val)
        else round(train_25k_hours + periodic_evals_hours, 4)
    )
    total_b3_usd_same_gpu = (
        None
        if (total_b3_hours_same_gpu is None or hourly_usd is None)
        else round(total_b3_hours_same_gpu * hourly_usd, 2)
    )

    return {
        "method": method,
        "validation_device": device_name,
        "gpu_tier": gpu_key,
        "modal_gpu_rate_usd_per_hour": hourly_usd,
        "rate_scope": "modal_gpu_compute_only_excluding_cpu_ram_overhead" if hourly_usd else None,
        "per_1000_step_eval": {
            "tiers": 3,
            "images_per_eval": 768,
            "inference_seconds": round(val_eval_infer_seconds, 2),
            "metric_seconds": round(val_eval_metric_seconds, 2),
            "wall_seconds": round(val_eval_wall_seconds, 2),
            "gpu_hours": round(per_eval_hours, 5),
            "estimated_gpu_usd": val_per_eval_usd,
        },
        "periodic_val_over_25000_steps": {
            "val_interval_steps": B3_VAL_INTERVAL,
            "num_periodic_evals": B3_NUM_PERIODIC_EVALS,
            "num_total_candidates_with_step0": B3_NUM_PERIODIC_EVALS + 1,
            "periodic_25_evals_wall_seconds": round(periodic_evals_sec, 2),
            "periodic_25_evals_gpu_hours": round(periodic_evals_hours, 4),
            "periodic_25_evals_estimated_gpu_usd": val_25_evals_usd,
            "including_step0_26_evals_wall_seconds": round(including_step0_sec, 2),
            "including_step0_26_evals_gpu_hours": round(including_step0_hours, 4),
        },
        "training_25000_steps_reference": {
            "b1_steady_sec_per_step": probe_sec_per_step,
            "b1_probe_device": probe_gpu,
            "same_gpu_as_b2_validation": same_gpu_train_and_val,
            "estimated_train_hours": None if train_25k_hours is None else round(train_25k_hours, 4),
            "estimated_total_b3_hours": total_b3_hours_same_gpu,
            "estimated_total_b3_gpu_usd": total_b3_usd_same_gpu,
            "validation_share_of_total_pct": (
                None
                if total_b3_hours_same_gpu in (None, 0.0)
                else round(100.0 * periodic_evals_hours / total_b3_hours_same_gpu, 2)
            ),
            "note": train_note,
        },
    }


def evaluate_method_zero_shot(
    *,
    method: str,
    benchmarks_root: Path,
    checkpoint: Path | None,
    fpn_checkpoint: Path | None,
    upstream: Path | None,
    output_dir: Path,
    vis_ids_json: Path,
    benchmarks_index: Path | None = None,
    val_benchmark_json: Path | None = None,
    expected_count: int = DEFAULT_EXPECTED_COUNT,
    workers: int = 2,
    allow_cpu: bool = False,
    untrained_lpips_for_test: bool = False,
    lpips_metric_override: LPIPSMetric | None = None,
    b1_probe_report_path: Path | None = None,
) -> dict[str, Any]:
    """Run B2 Step-0 zero-shot evaluation across val256_{mild,medium,severe} for one method."""
    if method not in ALL_METHODS:
        raise ValueError(f"Unsupported method: {method}")
    _assert_val_only(output_dir, split="val")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not allow_cpu:
        raise RuntimeError("CUDA GPU required for B2 validation; pass --allow-cpu only in tests")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    bench_verif = verify_val_only_benchmarks(
        benchmarks_root,
        index_json=benchmarks_index,
        val_benchmark_json=val_benchmark_json,
        expected_count=expected_count,
        workers=max(workers, 1),
    )

    vis_payload = json.loads(vis_ids_json.read_text(encoding="utf-8"))
    if vis_payload.get("split") != "val":
        raise ValueError(f"vis_ids_json must have split='val': {vis_ids_json}")
    vis_ids = set(vis_payload.get("ids") or [])
    if len(vis_ids) != VIS_NUM_IDS:
        raise ValueError(f"Expected {VIS_NUM_IDS} vis IDs, got {len(vis_ids)}")

    model: torch.nn.Module | None = None
    model_meta: dict[str, Any] = {
        "architecture": method,
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "init_step": 0,
        "upstream_commit": None,
    }
    fpn_hashes_before: dict[str, Any] | None = None
    fpn_verification: dict[str, Any] | None = None
    model_only_peak_vram_gb: float = 0.0

    t_overall0 = time.perf_counter()

    if method != "bicubic":
        if checkpoint is None:
            raise ValueError(f"--checkpoint is required for {method}")
        model, loaded_meta = load_track_a_model(
            method,
            checkpoint,
            fpn_checkpoint,
            upstream,
            device,
        )
        model.eval()
        if model.training:
            raise AssertionError(f"Failed to put {method} into eval() mode")
        model_meta = loaded_meta
        if method == "psfrgan":
            if not hasattr(model, "parse_net"):
                raise AssertionError("PSFRGAN missing parse_net")
            if model.parse_net.training or any(
                p.requires_grad for p in model.parse_net.parameters()
            ):
                raise AssertionError("PSFRGAN FPN must remain frozen and in eval() mode")
            fpn_hashes_before = compute_model_state_hashes(model.parse_net)

        # Warmup forward on 1 sample BEFORE loading LPIPS to capture pure model inference VRAM
        # and ensure CUDA kernel warmup does not skew per-tier inference timings.
        first_ds = FacePairs(benchmarks_root / VAL_TIERS[0], split="val")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            _ = model(first_ds[0]["lr"][None].to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()
            model_only_peak_vram_gb = round(
                torch.cuda.max_memory_allocated(device) / (1024**3), 4
            )

    if lpips_metric_override is not None:
        lpips_metric = lpips_metric_override
    elif untrained_lpips_for_test:
        class _DummyLPIPS(torch.nn.Module):
            def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return (a - b).abs().mean(dim=(1, 2, 3), keepdim=True)

        lpips_metric = LPIPSMetric(
            _DummyLPIPS().to(device).eval(),
            device,
            {"library": "test_dummy", "net": "alex", "version": "0.1", "crop_border": 0},
        )
    else:
        lpips_metric = make_lpips_metric(net="alex", version="0.1", device=device)

    method_out_dir = output_dir / "baseline_val" / method
    method_out_dir.mkdir(parents=True, exist_ok=True)

    per_tier: dict[str, dict[str, Any]] = {}
    for tier_name in VAL_TIERS:
        tier_dir = benchmarks_root / tier_name
        per_sample_csv = method_out_dir / f"{tier_name}_per_sample.csv"
        vis_samples_dir = output_dir / "visuals" / "samples" / tier_name / method
        tier_summary, _ = evaluate_single_val_tier(
            tier_name=tier_name,
            bench_dir=tier_dir,
            method=method,
            model=model,
            lpips_metric=lpips_metric,
            device=device,
            output_csv=per_sample_csv,
            vis_samples_dir=vis_samples_dir,
            vis_ids=vis_ids,
            expected_count=expected_count,
            workers=workers,
        )
        tier_summary["benchmark_verification"] = {
            "recipe_json_sha256": bench_verif["tiers"][tier_name]["recipe_json_sha256"],
            "pairs_csv_sha256": bench_verif["tiers"][tier_name]["pairs_csv_sha256"],
            "content_digest": bench_verif["tiers"][tier_name]["content_digest"],
            "hr_lr_content_digest": bench_verif["tiers"][tier_name]["hr_lr_content_digest"],
            "base_seed": BENCHMARK_SEEDS[("val", TIER_SUFFIXES[tier_name])],
        }
        per_tier[tier_name] = tier_summary

    if method == "psfrgan" and model is not None:
        fpn_hashes_after = compute_model_state_hashes(model.parse_net)
        fpn_frozen_ok = all(not p.requires_grad for p in model.parse_net.parameters())
        fpn_eval_ok = not model.parse_net.training
        fpn_unchanged = fpn_hashes_before == fpn_hashes_after
        fpn_verification = {
            "fpn_checkpoint": model_meta.get("fpn_checkpoint"),
            "fpn_checkpoint_sha256": model_meta.get("fpn_sha256"),
            "fpn_step": model_meta.get("fpn_step"),
            "all_requires_grad_false": fpn_frozen_ok,
            "eval_mode_preserved": fpn_eval_ok,
            "state_hashes_before": fpn_hashes_before,
            "state_hashes_after": fpn_hashes_after,
            "state_unchanged": fpn_unchanged,
        }
        if not (fpn_frozen_ok and fpn_eval_ok and fpn_unchanged):
            raise AssertionError("PSFRGAN parse_net (FPN) mutated or unfrozen during B2 eval")

    total_wall_with_setup = time.perf_counter() - t_overall0
    macro = summarize_three_tiers(per_tier)

    total_infer_sec = sum(float(per_tier[t]["inference_seconds"]) for t in VAL_TIERS)
    total_metric_sec = sum(float(per_tier[t]["metric_seconds"]) for t in VAL_TIERS)
    total_eval_wall_sec = sum(float(per_tier[t]["wall_seconds"]) for t in VAL_TIERS)
    max_eval_peak_vram_gb = max(float(per_tier[t]["eval_peak_vram_gb"]) for t in VAL_TIERS)

    b1_probe_payload = (
        json.loads(b1_probe_report_path.read_text(encoding="utf-8"))
        if (b1_probe_report_path is not None and b1_probe_report_path.is_file())
        else None
    )
    cost_est = estimate_b3_cost(
        method=method,
        device_name=device_name,
        val_eval_wall_seconds=total_eval_wall_sec,
        val_eval_infer_seconds=total_infer_sec,
        val_eval_metric_seconds=total_metric_sec,
        b1_probe_report=b1_probe_payload,
    )

    step0_json_path = method_out_dir / "step000000_val.json"
    result: dict[str, Any] = {
        "phase": "B2_zero_shot_val_gate",
        "method": method,
        "step": 0,
        "tag": "step000000_baseline",
        "is_step0_baseline": True,
        "eligible_best_candidate": method in TRAINABLE_ARCHS,
        "device": device_name,
        "runtime_versions": runtime_versions(),
        "metric_protocol": {
            "range_conversion": "((tensor + 1.0) / 2.0).clamp(0.0, 1.0)",
            "psnr_crop_border": RGB_CROP_BORDER,
            "ssim_crop_border": RGB_CROP_BORDER,
            "lpips_config": lpips_metric.config,
            "eval_mode": True,
            "amp_autocast_during_eval": False,
        },
        "model_provenance": model_meta,
        "fpn_verification": fpn_verification,
        "benchmarks_provenance": {
            "b1_benchmarks_index_sha256": bench_verif["b1_benchmarks_index_sha256"],
            "val_benchmark_json": bench_verif["val_benchmark_json"],
            "val_benchmark_json_sha256": bench_verif["val_benchmark_json_sha256"],
            "vis_ids_json_sha256": sha256_file(vis_ids_json),
            "vis_ids": sorted(vis_ids),
        },
        "per_tier": per_tier,
        "macro_mean": macro,
        "profiling": {
            "model_only_peak_vram_gb": model_only_peak_vram_gb,
            "eval_with_lpips_peak_vram_gb": max_eval_peak_vram_gb,
            "total_inference_seconds": round(total_infer_sec, 4),
            "total_metric_seconds": round(total_metric_sec, 4),
            "total_eval_wall_seconds": round(total_eval_wall_sec, 4),
            "total_seconds_including_setup": round(total_wall_with_setup, 4),
        },
        "b3_cost_estimate": cost_est,
        "guardrails": {
            "optimizer_steps": 0,
            "long_training_started": False,
            "checkpoints_created": 0,
            "test_inference": 0,
            "test_metrics": 0,
            "test_visuals": 0,
        },
    }
    step0_json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def build_candidate_registry(
    method_jsons: dict[str, Path],
    output_path: Path,
) -> dict[str, Any]:
    """Initialize Track B B3 candidate registry with Step-0 Track A checkpoints as official candidates."""
    for arch in TRAINABLE_ARCHS:
        if arch not in method_jsons or not method_jsons[arch].is_file():
            raise FileNotFoundError(f"Missing step000000_val.json for {arch}")

    models_reg: dict[str, Any] = {}
    for arch in TRAINABLE_ARCHS:
        jpath = method_jsons[arch]
        payload = json.loads(jpath.read_text(encoding="utf-8"))
        if int(payload.get("step", -1)) != 0 or payload.get("method") != arch:
            raise ValueError(f"Invalid step-0 baseline JSON for {arch}: {jpath}")
        score = float(payload["macro_mean"]["selection_score"])
        prov = payload["model_provenance"]
        entry = {
            "step": 0,
            "tag": "step000000_baseline",
            "is_step0_baseline": True,
            "checkpoint_path": prov["checkpoint_path"],
            "checkpoint_sha256": prov["checkpoint_sha256"],
            "init_track_a_step": prov["init_step"],
            "upstream_commit": prov["upstream_commit"],
            "fpn_checkpoint": prov.get("fpn_checkpoint"),
            "fpn_checkpoint_sha256": prov.get("fpn_sha256"),
            "val_json": str(jpath),
            "val_json_sha256": sha256_file(jpath),
            "macro_mean_lpips": score,
            "macro_mean_psnr_rgb": float(payload["macro_mean"]["psnr_rgb_mean"]),
            "macro_mean_ssim_rgb": float(payload["macro_mean"]["ssim_rgb_mean"]),
            "per_tier_means": {
                t: {
                    "psnr_rgb": float(payload["per_tier"][t]["psnr_rgb_mean"]),
                    "ssim_rgb": float(payload["per_tier"][t]["ssim_rgb_mean"]),
                    "lpips": float(payload["per_tier"][t]["lpips_mean"]),
                }
                for t in VAL_TIERS
            },
        }
        models_reg[arch] = {
            "selection_metric": "macro_mean_lpips",
            "selection_direction": "lower_is_better",
            "step0_baseline": entry,
            "best_candidate": dict(entry),
            "candidates": [dict(entry)],
        }

    bicubic_ref = None
    if "bicubic" in method_jsons and method_jsons["bicubic"].is_file():
        bpayload = json.loads(method_jsons["bicubic"].read_text(encoding="utf-8"))
        bicubic_ref = {
            "val_json": str(method_jsons["bicubic"]),
            "val_json_sha256": sha256_file(method_jsons["bicubic"]),
            "macro_mean_lpips": float(bpayload["macro_mean"]["selection_score"]),
            "macro_mean_psnr_rgb": float(bpayload["macro_mean"]["psnr_rgb_mean"]),
            "macro_mean_ssim_rgb": float(bpayload["macro_mean"]["ssim_rgb_mean"]),
        }

    registry = {
        "schema_version": 1,
        "phase": "B2_step0_initialized",
        "selection_metric": "macro_mean_lpips",
        "selection_direction": "lower_is_better",
        "bicubic_reference": bicubic_ref,
        "models": models_reg,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return registry


def register_candidate_checkpoint(
    *,
    registry_path: Path,
    arch: str,
    step: int,
    tag: str,
    checkpoint_path: str,
    checkpoint_sha256: str,
    val_json_path: Path,
) -> dict[str, Any]:
    """Append a validation candidate and update best_candidate ONLY if macro_mean_lpips strictly improves."""
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if arch not in registry.get("models", {}):
        raise KeyError(f"Architecture {arch} missing in candidate registry")
    val_payload = json.loads(val_json_path.read_text(encoding="utf-8"))
    score = float(val_payload["macro_mean"]["selection_score"])
    if not math.isfinite(score):
        raise FloatingPointError(f"Non-finite macro LPIPS in {val_json_path}")

    entry = {
        "step": int(step),
        "tag": tag,
        "is_step0_baseline": int(step) == 0,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "val_json": str(val_json_path),
        "val_json_sha256": sha256_file(val_json_path),
        "macro_mean_lpips": score,
        "macro_mean_psnr_rgb": float(val_payload["macro_mean"]["psnr_rgb_mean"]),
        "macro_mean_ssim_rgb": float(val_payload["macro_mean"]["ssim_rgb_mean"]),
        "per_tier_means": {
            t: {
                "psnr_rgb": float(val_payload["per_tier"][t]["psnr_rgb_mean"]),
                "ssim_rgb": float(val_payload["per_tier"][t]["ssim_rgb_mean"]),
                "lpips": float(val_payload["per_tier"][t]["lpips_mean"]),
            }
            for t in VAL_TIERS
        },
    }
    mreg = registry["models"][arch]
    mreg["candidates"].append(entry)
    best = mreg["best_candidate"]
    if score < float(best["macro_mean_lpips"]):
        mreg["best_candidate"] = dict(entry)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return registry


def build_tier_comparison_grid(
    *,
    tier_name: str,
    pairs_dir: Path,
    vis_ids: list[str],
    samples_root: Path,
    metric_csvs: dict[str, Path],
    output_png: Path,
) -> dict[str, Any]:
    """Build ONE 5-column comparison grid PNG (LR bicubic, SPARNet, HiFaceGAN, PSFRGAN, HR) for one val tier."""
    _assert_val_only(tier_name, split="val")
    _assert_val_only(pairs_dir, split="val")
    _assert_val_only(output_png, split="val")
    if len(vis_ids) < 1:
        raise ValueError("vis_ids must be non-empty")

    with (pairs_dir / "pairs.csv").open(newline="", encoding="utf-8") as stream:
        pair_rows = {}
        for row in csv.DictReader(stream):
            if row["split"] != "val":
                raise ValueError(f"Non-val row in {pairs_dir}: split={row['split']}")
            pair_rows[f"{row['source']}:{row['image_id']}"] = row

    metrics_by_method = {name: _load_metrics(metric_csvs[name]) for name in ALL_METHODS}
    columns = (
        ("lr_bicubic", "LR Bicubic (128->512)"),
        ("sparnet", "SPARNet (Step 0)"),
        ("hifacegan", "HiFaceGAN (Step 0)"),
        ("psfrgan", "PSFRGAN (Step 0)"),
        ("hr", "HR (Ground Truth)"),
    )

    banner_height = 46
    row_header_height = 84
    row_height = row_header_height + TILE_SIZE
    row_gap = 18
    width = PADDING * 2 + len(columns) * TILE_SIZE + (len(columns) - 1) * GAP
    height = (
        PADDING * 2
        + banner_height
        + len(vis_ids) * row_height
        + max(0, len(vis_ids) - 1) * row_gap
    )

    title_font = ImageFont.load_default(size=24)
    row_font = ImageFont.load_default(size=20)
    col_font = ImageFont.load_default(size=18)
    sub_font = ImageFont.load_default(size=14)

    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (PADDING, PADDING + 4),
        f"Track B Phase B2 Zero-Shot Validation | Tier: {tier_name} | Deterministic 2-ID SHA-256 Grid",
        fill=(15, 15, 15),
        font=title_font,
    )

    sample_entries: list[dict[str, Any]] = []
    for row_idx, image_id in enumerate(vis_ids):
        pair_row = pair_rows.get(image_id)
        if pair_row is None:
            raise ValueError(f"{tier_name}: vis ID {image_id} not found in pairs.csv")
        stem = image_id.replace(":", "__")
        y_row = PADDING + banner_height + row_idx * (row_height + row_gap)
        draw.text(
            (PADDING, y_row),
            f"[{row_idx + 1}/{len(vis_ids)}] {image_id}",
            fill=(20, 20, 20),
            font=row_font,
        )

        bic_png = samples_root / tier_name / "bicubic" / f"{stem}.png"
        if bic_png.is_file():
            lr_bicubic_img = _open_rgb_512(bic_png)
        else:
            with Image.open(pairs_dir / pair_row["lr_path"]) as opened:
                lr_bicubic_img = opened.convert("RGB").resize(
                    (TILE_SIZE, TILE_SIZE), Image.Resampling.BICUBIC
                )
        hr_img = _open_rgb_512(pairs_dir / pair_row["hr_path"])

        tiles = {
            "lr_bicubic": lr_bicubic_img,
            "sparnet": _open_rgb_512(samples_root / tier_name / "sparnet" / f"{stem}.png"),
            "hifacegan": _open_rgb_512(samples_root / tier_name / "hifacegan" / f"{stem}.png"),
            "psfrgan": _open_rgb_512(samples_root / tier_name / "psfrgan" / f"{stem}.png"),
            "hr": hr_img,
        }

        y_col_label = y_row + 28
        y_sub_label = y_row + 52
        y_img = y_row + row_header_height
        sample_metrics: dict[str, dict[str, float]] = {}

        for col_idx, (key, title) in enumerate(columns):
            x = PADDING + col_idx * (TILE_SIZE + GAP)
            draw.text((x, y_col_label), title, fill=(15, 15, 15), font=col_font)
            if key == "hr":
                subtext = "CelebA-HQ 512x512 Target"
            else:
                csv_key = "bicubic" if key == "lr_bicubic" else key
                mrow = metrics_by_method[csv_key].get(image_id)
                subtext = _format_metrics(mrow)
                if mrow:
                    sample_metrics[key] = {
                        "psnr_rgb": float(mrow["psnr_rgb"]),
                        "ssim_rgb": float(mrow["ssim_rgb"]),
                        "lpips": float(mrow["lpips"]),
                    }
            draw.text((x, y_sub_label), subtext, fill=(65, 65, 65), font=sub_font)
            canvas.paste(tiles[key], (x, y_img))

        sample_entries.append({"id": image_id, "metrics": sample_metrics})

    output_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_png, format="PNG")
    return {
        "tier": TIER_SUFFIXES[tier_name],
        "benchmark_name": tier_name,
        "split": "val",
        "grid_png": str(output_png),
        "grid_png_sha256": sha256_file(output_png),
        "width": width,
        "height": height,
        "columns": [c[0] for c in columns],
        "samples": sample_entries,
    }


def compile_b2_report(
    *,
    output_dir: Path,
    benchmarks_root: Path,
    vis_ids_json: Path,
    b1_probe_report_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble grids, candidate_registry.json, and final b2_zero_shot_report.json."""
    vis_payload = json.loads(vis_ids_json.read_text(encoding="utf-8"))
    if vis_payload.get("split") != "val":
        raise ValueError("vis_ids_json split must be 'val'")
    vis_ids = list(vis_payload["ids"])

    method_jsons = {
        m: output_dir / "baseline_val" / m / "step000000_val.json"
        for m in ALL_METHODS
    }
    method_payloads: dict[str, dict[str, Any]] = {}
    for m, jpath in method_jsons.items():
        if not jpath.is_file():
            raise FileNotFoundError(f"Missing step000000_val.json for {m}: {jpath}")
        method_payloads[m] = json.loads(jpath.read_text(encoding="utf-8"))

    # Verify all methods used identical frozen validation benchmarks and exact 256 count/tier.
    ref_provenance = {
        t: method_payloads["bicubic"]["per_tier"][t]["benchmark_verification"]
        for t in VAL_TIERS
    }
    ref_index_sha = method_payloads["bicubic"]["benchmarks_provenance"]["b1_benchmarks_index_sha256"]
    for m in ALL_METHODS:
        p = method_payloads[m]
        if p["benchmarks_provenance"]["b1_benchmarks_index_sha256"] != ref_index_sha:
            raise ValueError(f"{m} evaluated against different b1_benchmarks_index_sha256")
        for t in VAL_TIERS:
            tentry = p["per_tier"][t]
            if tentry["count"] != method_payloads["bicubic"]["per_tier"][t]["count"]:
                raise ValueError(f"{m} {t} count mismatch")
            if tentry["benchmark_verification"] != ref_provenance[t]:
                raise ValueError(f"{m} {t} benchmark provenance hash mismatch")
            if not tentry["all_metrics_finite"]:
                raise AssertionError(f"{m} {t} contains non-finite metrics")

    psfr_fpn = method_payloads["psfrgan"].get("fpn_verification") or {}
    if not (
        psfr_fpn.get("all_requires_grad_false")
        and psfr_fpn.get("eval_mode_preserved")
        and psfr_fpn.get("state_unchanged")
    ):
        raise AssertionError("PSFRGAN FPN frozen invariant failed in B2 validation")

    # Build candidate registry initializing Step 0 as best_candidate
    registry_path = output_dir / "candidate_registry.json"
    registry = build_candidate_registry(method_jsons, registry_path)

    # Build one 5-panel grid PNG per tier
    visuals_dir = output_dir / "visuals"
    samples_root = visuals_dir / "samples"
    tier_grids: dict[str, Any] = {}
    for tier_name in VAL_TIERS:
        metric_csvs = {
            m: output_dir / "baseline_val" / m / f"{tier_name}_per_sample.csv"
            for m in ALL_METHODS
        }
        grid_png = visuals_dir / f"{tier_name}_grid.png"
        tier_grids[tier_name] = build_tier_comparison_grid(
            tier_name=tier_name,
            pairs_dir=benchmarks_root / tier_name,
            vis_ids=vis_ids,
            samples_root=samples_root,
            metric_csvs=metric_csvs,
            output_png=grid_png,
        )

    visuals_manifest = {
        "phase": "B2_zero_shot_val_gate",
        "split": "val",
        "test_visuals": 0,
        "selected_val_ids_json": str(vis_ids_json),
        "selected_val_ids_sha256": sha256_file(vis_ids_json),
        "vis_ids": vis_ids,
        "grids": tier_grids,
    }
    visuals_manifest_path = visuals_dir / "visuals_manifest.json"
    visuals_manifest_path.write_text(
        json.dumps(visuals_manifest, indent=2) + "\n", encoding="utf-8"
    )

    # Rankings & comparison table
    ranking_macro_lpips = sorted(
        (
            {
                "rank": 0,
                "method": m,
                "device": method_payloads[m]["device"],
                "macro_mean_lpips": float(method_payloads[m]["macro_mean"]["lpips_mean"]),
                "macro_mean_psnr_rgb": float(method_payloads[m]["macro_mean"]["psnr_rgb_mean"]),
                "macro_mean_ssim_rgb": float(method_payloads[m]["macro_mean"]["ssim_rgb_mean"]),
                "delta_lpips_vs_bicubic": (
                    float(method_payloads[m]["macro_mean"]["lpips_mean"])
                    - float(method_payloads["bicubic"]["macro_mean"]["lpips_mean"])
                ),
                "delta_psnr_vs_bicubic": (
                    float(method_payloads[m]["macro_mean"]["psnr_rgb_mean"])
                    - float(method_payloads["bicubic"]["macro_mean"]["psnr_rgb_mean"])
                ),
            }
            for m in ALL_METHODS
        ),
        key=lambda row: row["macro_mean_lpips"],
    )
    for idx, row in enumerate(ranking_macro_lpips, start=1):
        row["rank"] = idx

    per_tier_table: dict[str, dict[str, Any]] = {}
    for tier_name in VAL_TIERS:
        per_tier_table[tier_name] = {
            m: {
                "psnr_rgb": float(method_payloads[m]["per_tier"][tier_name]["psnr_rgb_mean"]),
                "ssim_rgb": float(method_payloads[m]["per_tier"][tier_name]["ssim_rgb_mean"]),
                "lpips": float(method_payloads[m]["per_tier"][tier_name]["lpips_mean"]),
                "inference_seconds": method_payloads[m]["per_tier"][tier_name]["inference_seconds"],
                "metric_seconds": method_payloads[m]["per_tier"][tier_name]["metric_seconds"],
                "wall_seconds": method_payloads[m]["per_tier"][tier_name]["wall_seconds"],
                "eval_peak_vram_gb": method_payloads[m]["per_tier"][tier_name]["eval_peak_vram_gb"],
            }
            for m in ALL_METHODS
        }

    b1_probe_payload = (
        json.loads(b1_probe_report_path.read_text(encoding="utf-8"))
        if (b1_probe_report_path is not None and b1_probe_report_path.is_file())
        else None
    )

    b3_projections = {
        m: estimate_b3_cost(
            method=m,
            device_name=method_payloads[m]["device"],
            val_eval_wall_seconds=method_payloads[m]["profiling"]["total_eval_wall_seconds"],
            val_eval_infer_seconds=method_payloads[m]["profiling"]["total_inference_seconds"],
            val_eval_metric_seconds=method_payloads[m]["profiling"]["total_metric_seconds"],
            b1_probe_report=b1_probe_payload,
        )
        for m in ALL_METHODS
    }

    report = {
        "phase": "B2_zero_shot_val_gate",
        "selection_metric": "macro_mean_lpips",
        "selection_direction": "lower_is_better",
        "b1_benchmarks_index_sha256": ref_index_sha,
        "val_benchmark_json_sha256": method_payloads["bicubic"]["benchmarks_provenance"][
            "val_benchmark_json_sha256"
        ],
        "expected_count_per_tier": method_payloads["bicubic"]["per_tier"][VAL_TIERS[0]]["count"],
        "ranking_by_macro_mean_lpips": ranking_macro_lpips,
        "per_tier_summary": per_tier_table,
        "profiling_summary": {
            m: {
                "device": method_payloads[m]["device"],
                **method_payloads[m]["profiling"],
            }
            for m in ALL_METHODS
        },
        "b3_cost_estimates": b3_projections,
        "step0_candidate_registry_path": str(registry_path),
        "step0_candidate_registry_sha256": sha256_file(registry_path),
        "visuals_manifest_path": str(visuals_manifest_path),
        "visuals_manifest_sha256": sha256_file(visuals_manifest_path),
        "psfrgan_fpn_verification": psfr_fpn,
        "methods": method_payloads,
        "guardrails": {
            "optimizer_steps": 0,
            "long_training_started": False,
            "checkpoints_created": 0,
            "test_inference": 0,
            "test_metrics": 0,
            "test_visuals": 0,
            "hyperparameter_changes_from_visuals": 0,
        },
    }
    report_path = output_dir / "reports" / "b2_zero_shot_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_vis = sub.add_parser("select-vis-ids")
    p_vis.add_argument("--val-benchmark-json", type=Path, default=Path("benchmarks/celebahq_val_256.json"))
    p_vis.add_argument("--count", type=int, default=VIS_NUM_IDS)
    p_vis.add_argument("--seed-tag", type=str, default=VIS_SEED_TAG)
    p_vis.add_argument("--output", type=Path, required=True)

    p_eval = sub.add_parser("eval-method")
    p_eval.add_argument("--method", choices=ALL_METHODS, required=True)
    p_eval.add_argument("--benchmarks-root", type=Path, required=True)
    p_eval.add_argument("--benchmarks-index", type=Path, default=None)
    p_eval.add_argument("--val-benchmark-json", type=Path, default=Path("benchmarks/celebahq_val_256.json"))
    p_eval.add_argument("--checkpoint", type=Path, default=None)
    p_eval.add_argument("--fpn-checkpoint", type=Path, default=None)
    p_eval.add_argument("--upstream", type=Path, default=None)
    p_eval.add_argument("--vis-ids-json", type=Path, required=True)
    p_eval.add_argument("--output-dir", type=Path, required=True)
    p_eval.add_argument("--expected-count", type=int, default=DEFAULT_EXPECTED_COUNT)
    p_eval.add_argument("--workers", type=int, default=2)
    p_eval.add_argument("--allow-cpu", action="store_true")
    p_eval.add_argument("--untrained-lpips-for-test", action="store_true")
    p_eval.add_argument("--b1-probe-report", type=Path, default=None)

    p_rep = sub.add_parser("compile-report")
    p_rep.add_argument("--output-dir", type=Path, required=True)
    p_rep.add_argument("--benchmarks-root", type=Path, required=True)
    p_rep.add_argument("--vis-ids-json", type=Path, required=True)
    p_rep.add_argument("--b1-probe-report", type=Path, default=None)

    args = parser.parse_args()
    if args.action == "select-vis-ids":
        out = select_deterministic_val_vis_ids(
            benchmark_json=args.val_benchmark_json,
            count=args.count,
            seed_tag=args.seed_tag,
            output_json=args.output,
        )
        print(json.dumps(out, indent=2))
    elif args.action == "eval-method":
        out = evaluate_method_zero_shot(
            method=args.method,
            benchmarks_root=args.benchmarks_root,
            checkpoint=args.checkpoint,
            fpn_checkpoint=args.fpn_checkpoint,
            upstream=args.upstream,
            output_dir=args.output_dir,
            vis_ids_json=args.vis_ids_json,
            benchmarks_index=args.benchmarks_index,
            val_benchmark_json=args.val_benchmark_json,
            expected_count=args.expected_count,
            workers=args.workers,
            allow_cpu=args.allow_cpu,
            untrained_lpips_for_test=args.untrained_lpips_for_test,
            b1_probe_report_path=args.b1_probe_report,
        )
        print(json.dumps(out, indent=2))
    else:
        out = compile_b2_report(
            output_dir=args.output_dir,
            benchmarks_root=args.benchmarks_root,
            vis_ids_json=args.vis_ids_json,
            b1_probe_report_path=args.b1_probe_report,
        )
        print(json.dumps({k: v for k, v in out.items() if k != "methods"}, indent=2))


if __name__ == "__main__":
    main()
