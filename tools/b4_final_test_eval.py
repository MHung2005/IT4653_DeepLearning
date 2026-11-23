"""Track B Phase B4: Final Test Evaluation on frozen test_{mild,medium,severe} tiers.

Strict protocol matching Track A / Phase B2:
- Locked checkpoints & SHA-256 read from runs/track_b_b3_v1/reports/b4_preflight_modal_lock.json.
- Pre-test verification gate: SHA-256, architecture, adaptation_step, and for PSFRGAN:
  direct inspection of checkpoint['model_state'] for parse_net.* keys, external FPN 10k SHA-256,
  and bit-exact state/eval/frozen verification of model.parse_net before AND after inference.
- Frozen test_mild, test_medium, test_severe verified via B1 index + data/manifest.csv (2,824 unique IDs).
- FP32 eval() + torch.inference_mode(), [-1, 1] -> [0, 1] clamp, RGB PSNR/SSIM (crop=4), LPIPS Alex v0.1 (crop=0).
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from face_sr.degradation import runtime_versions
from face_sr.evaluation import RGB_CROP_BORDER, evaluate_sample
from face_sr.hifacegan import UPSTREAM_COMMIT as HIFACEGAN_COMMIT, make_hifacegan
from face_sr.metrics import LPIPSMetric, make_lpips_metric
from face_sr.pairs import FacePairs
from face_sr.psfrgan import (
    PSFRGANX4,
    UPSTREAM_COMMIT as PSFRGAN_COMMIT,
    make_psfr_generator,
    make_psfr_parse,
)
from face_sr.sparnet import UPSTREAM_COMMIT as SPARNET_COMMIT, make_sparnet
from tools.b1_calibration_and_profile import (
    ARCH_DEFAULTS,
    compute_model_state_hashes,
    sha256_file,
)
from tools.build_track_b_pairs import BENCHMARK_SEEDS, verify_frozen_subset


TEST_TIERS: tuple[str, ...] = ("test_mild", "test_medium", "test_severe")
TEST_TIER_SUFFIXES: dict[str, str] = {
    "test_mild": "mild",
    "test_medium": "medium",
    "test_severe": "severe",
}
ALL_METHODS: tuple[str, ...] = ("bicubic", "sparnet", "psfrgan", "hifacegan")
TRAINABLE_ARCHS: tuple[str, ...] = ("sparnet", "psfrgan", "hifacegan")
EXPECTED_TEST_COUNT = 2824
EXPECTED_MANIFEST_SHA256 = "1b3c0a29d4618dbfa2c603e86f4ab713b64fb29f7679aacd86b270165d83e5c7"

UPSTREAM_COMMITS: dict[str, str] = {
    "sparnet": SPARNET_COMMIT,
    "psfrgan": PSFRGAN_COMMIT,
    "hifacegan": HIFACEGAN_COMMIT,
}


def load_locked_config(lock_json: Path) -> dict[str, Any]:
    if not lock_json.is_file():
        raise FileNotFoundError(f"Missing B4 preflight lock config: {lock_json}")
    payload = json.loads(lock_json.read_text(encoding="utf-8"))
    models = payload.get("models") or {}
    for arch in TRAINABLE_ARCHS:
        if arch not in models:
            raise KeyError(f"Lock config missing model entry: {arch}")
        checks = models[arch].get("checks") or {}
        if not all(checks.values()):
            raise ValueError(f"Lock config has failed preflight checks for {arch}: {checks}")
    return payload


def load_manifest_test_ids(manifest_path: Path) -> tuple[list[str], str]:
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != EXPECTED_MANIFEST_SHA256:
        raise ValueError(
            f"Manifest SHA-256 mismatch: expected {EXPECTED_MANIFEST_SHA256}, got {manifest_sha}"
        )
    test_ids: list[str] = []
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row["split"] == "test":
                test_ids.append(f"{row['source']}:{row['image_id']}")
    if len(test_ids) != EXPECTED_TEST_COUNT or len(set(test_ids)) != EXPECTED_TEST_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_TEST_COUNT} unique test IDs in manifest, "
            f"got total={len(test_ids)} unique={len(set(test_ids))}"
        )
    return test_ids, manifest_sha


def verify_test_benchmarks(
    benchmarks_root: Path,
    manifest_path: Path,
    *,
    index_json: Path | None = None,
    expected_count: int = EXPECTED_TEST_COUNT,
    workers: int = 4,
) -> dict[str, Any]:
    """Verify frozen test_{mild,medium,severe} against B1 index and data/manifest.csv."""
    test_ids, manifest_sha = load_manifest_test_ids(manifest_path)
    resolved_index = index_json or (benchmarks_root / "b1_benchmarks_index.json")
    if not resolved_index.is_file():
        raise FileNotFoundError(f"Missing B1 benchmarks index: {resolved_index}")

    index_sha = sha256_file(resolved_index)
    index_payload = json.loads(resolved_index.read_text(encoding="utf-8"))
    benchmarks_map = index_payload.get("benchmarks") or {}

    verified_tiers: dict[str, Any] = {}
    tier_id_sets: dict[str, set[str]] = {}
    for tier_name in TEST_TIERS:
        if tier_name not in benchmarks_map:
            raise KeyError(f"Frozen benchmark index missing {tier_name}")
        bench_dir = benchmarks_root / tier_name
        suffix = TEST_TIER_SUFFIXES[tier_name]
        entry = benchmarks_map[tier_name]
        tier_verif = verify_frozen_subset(
            name=tier_name,
            bench_dir=bench_dir,
            index_entry=entry,
            expected_count=expected_count,
            expected_splits=["test"],
            expected_manifest_sha=manifest_sha,
            expected_selected_ids=test_ids,
            expected_tiers=[suffix] * expected_count,
            expected_base_seed=BENCHMARK_SEEDS[("test", suffix)],
            expected_epoch=0,
            workers=workers,
        )
        # Double-check exact IDs via FacePairs
        ds = FacePairs(bench_dir, split="test")
        ds_ids = [f"{r['source']}:{r['image_id']}" for r in ds.rows]
        if len(ds_ids) != expected_count or len(set(ds_ids)) != expected_count:
            raise ValueError(
                f"{tier_name}: FacePairs returned total={len(ds_ids)} unique={len(set(ds_ids))}, expected {expected_count}"
            )
        if set(ds_ids) != set(test_ids):
            raise ValueError(f"{tier_name}: FacePairs IDs differ from manifest test IDs")
        tier_id_sets[tier_name] = set(ds_ids)
        verified_tiers[tier_name] = tier_verif

    # Assert identical ID sets across all 3 tiers
    if not (tier_id_sets["test_mild"] == tier_id_sets["test_medium"] == tier_id_sets["test_severe"]):
        raise ValueError("Test tier ID sets do not match across test_mild, test_medium, test_severe")

    return {
        "benchmarks_root": str(benchmarks_root),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "b1_benchmarks_index_path": str(resolved_index),
        "b1_benchmarks_index_sha256": index_sha,
        "expected_count_per_tier": expected_count,
        "all_tiers_share_identical_2824_hr_ids": True,
        "track_a_shared_hr_id_set_note": (
            "All three Track B test tiers (test_mild, test_medium, test_severe) share the exact same "
            "2,824 unique HR images (split=='test' from data/manifest.csv), identical to the HR ID set "
            "previously evaluated in Track A."
        ),
        "tiers": verified_tiers,
    }


def verify_and_load_locked_model(
    architecture: str,
    lock_config: dict[str, Any],
    device: torch.device,
    upstream: Path | None = None,
) -> tuple[torch.nn.Module, dict[str, Any], dict[str, Any] | None]:
    """Verify SHA-256, architecture, adaptation_step (and PSFRGAN FPN) BEFORE opening test."""
    if architecture not in TRAINABLE_ARCHS:
        raise ValueError(f"Unsupported architecture: {architecture}")

    locked = lock_config["models"][architecture]
    ckpt_path = Path(locked["modal_path"])
    expected_sha = locked["actual_sha256"]
    expected_step = int(locked["best_reference"]["adaptation_step"])

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Locked checkpoint missing: {ckpt_path}")

    actual_sha = sha256_file(ckpt_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"{architecture} SHA-256 mismatch! expected={expected_sha}, actual={actual_sha}"
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_arch = ckpt.get("architecture")
    ckpt_step = ckpt.get("adaptation_step")
    ckpt_opt_step = ckpt.get("optimizer_steps_completed")
    if ckpt_arch != architecture:
        raise ValueError(f"{architecture} checkpoint architecture mismatch: {ckpt_arch}")
    if ckpt_step != expected_step or ckpt_opt_step != expected_step:
        raise ValueError(
            f"{architecture} checkpoint step mismatch: expected={expected_step}, "
            f"adaptation_step={ckpt_step}, optimizer_steps_completed={ckpt_opt_step}"
        )

    ident = ckpt.get("identity") or {}
    model_args = ident.get("model_args") or {}
    resolved_upstream = upstream

    meta: dict[str, Any] = {
        "architecture": architecture,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": actual_sha,
        "locked_sha256_verified": True,
        "adaptation_step": ckpt_step,
        "optimizer_steps_completed": ckpt_opt_step,
        "init_track_a_step": ident.get("init_track_a_step"),
        "track_a_checkpoint_sha256": ident.get("track_a_checkpoint_sha256"),
        "upstream_commit": UPSTREAM_COMMITS[architecture],
        "model_args": model_args,
    }
    fpn_verification: dict[str, Any] | None = None

    if architecture == "sparnet":
        model = make_sparnet(resolved_upstream, **model_args)
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()
    elif architecture == "hifacegan":
        model = make_hifacegan(resolved_upstream, **model_args)
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()
    elif architecture == "psfrgan":
        model_state = ckpt["model_state"]
        parse_net_keys = sorted([k for k in model_state.keys() if k.startswith("parse_net.")])
        generator_keys = sorted([k for k in model_state.keys() if k.startswith("generator.")])
        other_keys = sorted(
            [k for k in model_state.keys() if not k.startswith("parse_net.") and not k.startswith("generator.")]
        )

        # Verify external FPN 10k checkpoint SHA-256
        locked_fpn = locked["fpn_verification"]
        fpn_path = Path(locked_fpn["fpn_checkpoint_path"])
        expected_fpn_sha = locked_fpn["fpn_actual_file_sha256"]
        if not fpn_path.is_file():
            raise FileNotFoundError(f"Locked external FPN checkpoint missing: {fpn_path}")
        actual_fpn_sha = sha256_file(fpn_path)
        if actual_fpn_sha != expected_fpn_sha:
            raise ValueError(
                f"External FPN 10k SHA-256 mismatch! expected={expected_fpn_sha}, actual={actual_fpn_sha}"
            )

        fpn_ckpt = torch.load(fpn_path, map_location="cpu", weights_only=False)
        fpn_ident = fpn_ckpt.get("identity") or {}
        if fpn_ident.get("model") != "PSFR-FPN-x4" or fpn_ckpt.get("step") != 10_000:
            raise ValueError(
                f"Expected external FPN PSFR-FPN-x4 step 10000, got {fpn_ident.get('model')} step {fpn_ckpt.get('step')}"
            )

        # Build reference ParseNet directly from external FPN 10k checkpoint
        ref_parse_net = make_psfr_parse(resolved_upstream)
        ref_parse_net.load_state_dict(fpn_ckpt["model_state"])
        for p in ref_parse_net.parameters():
            p.requires_grad = False
        ref_parse_net.eval()
        ref_fpn_hashes = compute_model_state_hashes(ref_parse_net)

        # Build PSFRGANX4 and load checkpoint["model_state"]
        parse_net = make_psfr_parse(resolved_upstream)
        parse_net.load_state_dict(fpn_ckpt["model_state"])
        generator = make_psfr_generator(resolved_upstream, **model_args)
        model = PSFRGANX4(parse_net, generator)

        if parse_net_keys:
            model.load_state_dict(model_state, strict=True)
        else:
            model.generator.load_state_dict(
                {k.removeprefix("generator."): v for k, v in model_state.items()},
                strict=True,
            )

        model.to(device).eval()
        model.parse_net.eval()
        for p in model.parse_net.parameters():
            p.requires_grad = False

        loaded_fpn_hashes = compute_model_state_hashes(model.parse_net)
        all_frozen = all(not p.requires_grad for p in model.parse_net.parameters())
        eval_mode = not model.parse_net.training

        if loaded_fpn_hashes != ref_fpn_hashes:
            raise AssertionError(
                f"Loaded model.parse_net state hashes DO NOT MATCH locked external FPN 10k!\n"
                f"expected={ref_fpn_hashes}\nloaded={loaded_fpn_hashes}"
            )
        if not all_frozen or not eval_mode:
            raise AssertionError(
                f"model.parse_net invariant violated: all_frozen={all_frozen}, eval_mode={eval_mode}"
            )

        fpn_verification = {
            "checkpoint_model_state_has_parse_net_keys": bool(parse_net_keys),
            "checkpoint_parse_net_key_count": len(parse_net_keys),
            "checkpoint_generator_key_count": len(generator_keys),
            "checkpoint_other_key_count": len(other_keys),
            "external_fpn_checkpoint_path": str(fpn_path),
            "external_fpn_checkpoint_sha256": actual_fpn_sha,
            "external_fpn_sha256_verified": True,
            "external_fpn_reference_hashes": ref_fpn_hashes,
            "loaded_parse_net_hashes_pre_eval": loaded_fpn_hashes,
            "matches_locked_external_fpn_pre_eval": True,
            "all_requires_grad_false_pre_eval": all_frozen,
            "eval_mode_pre_eval": eval_mode,
        }
        meta["fpn_checkpoint_path"] = str(fpn_path)
        meta["fpn_checkpoint_sha256"] = actual_fpn_sha

    # Ensure model is FP32 and eval()
    if model.training:
        raise AssertionError(f"Model {architecture} must be in eval() mode")
    return model, meta, fpn_verification


def evaluate_single_test_tier(
    *,
    tier_name: str,
    bench_dir: Path,
    method: str,
    model: torch.nn.Module | None,
    lpips_metric: LPIPSMetric,
    device: torch.device,
    output_csv: Path,
    expected_count: int = EXPECTED_TEST_COUNT,
    workers: int = 2,
) -> dict[str, Any]:
    """Evaluate one frozen test tier with exact B2/Track A FP32 eval protocol."""
    dataset = FacePairs(bench_dir, split="test")
    if len(dataset) != expected_count:
        raise ValueError(f"{tier_name}: expected {expected_count} test images, got {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )

    if model is not None and model.training:
        raise AssertionError(f"Model {method} must be in eval() mode during test evaluation")

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    rows: list[dict[str, Any]] = []
    infer_ms_list: list[float] = []
    metric_ms_list: list[float] = []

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

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_sec = time.perf_counter() - wall_t0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**3))
        if device.type == "cuda"
        else 0.0
    )

    if len(rows) != expected_count or len({r["id"] for r in rows}) != expected_count:
        raise ValueError(f"{tier_name}: expected {expected_count} unique evaluated rows, got {len(rows)}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "psnr_rgb", "ssim_rgb", "lpips"])
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "id": r["id"],
                    "psnr_rgb": f"{r['psnr_rgb']:.6f}",
                    "ssim_rgb": f"{r['ssim_rgb']:.6f}",
                    "lpips": f"{r['lpips']:.6f}",
                }
            )

    psnrs = [r["psnr_rgb"] for r in rows]
    ssims = [r["ssim_rgb"] for r in rows]
    lpipss = [r["lpips"] for r in rows]
    infer_sec = sum(infer_ms_list) / 1000.0
    metric_sec = sum(metric_ms_list) / 1000.0

    return {
        "tier": TEST_TIER_SUFFIXES[tier_name],
        "benchmark_name": tier_name,
        "split": "test",
        "count": len(rows),
        "unique_id_count": len({r["id"] for r in rows}),
        "all_metrics_finite": True,
        "psnr_rgb_mean": float(statistics.fmean(psnrs)),
        "psnr_rgb_std": float(statistics.pstdev(psnrs)),
        "psnr_rgb_median": float(statistics.median(psnrs)),
        "psnr_rgb_min": float(min(psnrs)),
        "psnr_rgb_max": float(max(psnrs)),
        "ssim_rgb_mean": float(statistics.fmean(ssims)),
        "ssim_rgb_std": float(statistics.pstdev(ssims)),
        "ssim_rgb_median": float(statistics.median(ssims)),
        "ssim_rgb_min": float(min(ssims)),
        "ssim_rgb_max": float(max(ssims)),
        "lpips_mean": float(statistics.fmean(lpipss)),
        "lpips_std": float(statistics.pstdev(lpipss)),
        "lpips_median": float(statistics.median(lpipss)),
        "lpips_min": float(min(lpipss)),
        "lpips_max": float(max(lpipss)),
        "inference_seconds": round(infer_sec, 4),
        "metric_seconds": round(metric_sec, 4),
        "wall_seconds": round(wall_sec, 4),
        "inference_ms_mean": round(float(statistics.fmean(infer_ms_list)), 4),
        "inference_ms_median": round(float(statistics.median(infer_ms_list)), 4),
        "metric_ms_mean": round(float(statistics.fmean(metric_ms_list)), 4),
        "eval_peak_vram_gb": round(peak_vram_gb, 4),
        "csv_path": str(output_csv),
        "csv_sha256": sha256_file(output_csv),
    }


def evaluate_method_b4_test(
    *,
    method: str,
    lock_json: Path,
    benchmarks_root: Path,
    manifest_path: Path,
    output_dir: Path,
    upstream: Path | None = None,
    workers: int = 2,
) -> dict[str, Any]:
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method: {method}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for official Track B B4 evaluation")
    device = torch.device("cuda")

    lock_config = load_locked_config(lock_json)

    # 1. Verify checkpoint & FPN BEFORE touching test_*
    model: torch.nn.Module | None = None
    model_meta: dict[str, Any] = {"method": method}
    fpn_verif: dict[str, Any] | None = None

    if method != "bicubic":
        model, model_meta, fpn_verif = verify_and_load_locked_model(
            architecture=method,
            lock_config=lock_config,
            device=device,
            upstream=upstream,
        )
    else:
        model_meta = {
            "architecture": "bicubic",
            "checkpoint_path": None,
            "checkpoint_sha256": None,
            "adaptation_step": None,
        }

    # 2. Verify frozen test benchmarks against B1 index & manifest
    bench_verif = verify_test_benchmarks(
        benchmarks_root=benchmarks_root,
        manifest_path=manifest_path,
        expected_count=EXPECTED_TEST_COUNT,
        workers=4,
    )

    # 3. Evaluate all 3 test tiers under exact B2 FP32 protocol
    lpips_metric = make_lpips_metric(net="alex", version="0.1", device=device)
    method_dir = output_dir / method
    method_dir.mkdir(parents=True, exist_ok=True)

    per_tier: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()
    for tier_name in TEST_TIERS:
        tier_res = evaluate_single_test_tier(
            tier_name=tier_name,
            bench_dir=benchmarks_root / tier_name,
            method=method,
            model=model,
            lpips_metric=lpips_metric,
            device=device,
            output_csv=method_dir / f"{tier_name}_{method}.csv",
            expected_count=EXPECTED_TEST_COUNT,
            workers=workers,
        )
        per_tier[tier_name] = tier_res
    total_wall_sec = time.perf_counter() - t0

    # Post-eval FPN invariance check for PSFRGAN
    if method == "psfrgan" and model is not None and fpn_verif is not None:
        post_fpn_hashes = compute_model_state_hashes(model.parse_net)
        post_frozen = all(not p.requires_grad for p in model.parse_net.parameters())
        post_eval = not model.parse_net.training
        if post_fpn_hashes != fpn_verif["external_fpn_reference_hashes"]:
            raise AssertionError("PSFRGAN model.parse_net mutated during test evaluation!")
        if not post_frozen or not post_eval:
            raise AssertionError("PSFRGAN model.parse_net eval/frozen invariant violated post-eval!")
        fpn_verif["loaded_parse_net_hashes_post_eval"] = post_fpn_hashes
        fpn_verif["state_unchanged_post_eval"] = True
        fpn_verif["all_requires_grad_false_post_eval"] = post_frozen
        fpn_verif["eval_mode_post_eval"] = post_eval

    macro = {
        "weighting": "unweighted_equal_3_tiers",
        "tiers_included": list(TEST_TIERS),
        "images_per_tier": EXPECTED_TEST_COUNT,
        "total_evaluations": EXPECTED_TEST_COUNT * len(TEST_TIERS),
        "psnr_rgb_mean": float(statistics.fmean(per_tier[t]["psnr_rgb_mean"] for t in TEST_TIERS)),
        "ssim_rgb_mean": float(statistics.fmean(per_tier[t]["ssim_rgb_mean"] for t in TEST_TIERS)),
        "lpips_mean": float(statistics.fmean(per_tier[t]["lpips_mean"] for t in TEST_TIERS)),
        "primary_metric": "macro_mean_lpips",
        "primary_direction": "lower_is_better",
    }

    summary = {
        "phase": "B4_final_test_evaluation",
        "method": method,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(device),
        "runtime_versions": runtime_versions(),
        "protocol": {
            "precision": "fp32_eval",
            "amp_enabled": False,
            "range_conversion": "[-1, 1] -> [0, 1] clamped",
            "psnr_rgb_crop": RGB_CROP_BORDER,
            "ssim_rgb_crop": RGB_CROP_BORDER,
            "lpips_config": lpips_metric.config,
        },
        "model": model_meta,
        "psfrgan_fpn_verification": fpn_verif,
        "benchmark_verification": {
            "manifest_sha256": bench_verif["manifest_sha256"],
            "b1_benchmarks_index_sha256": bench_verif["b1_benchmarks_index_sha256"],
            "expected_count_per_tier": EXPECTED_TEST_COUNT,
            "tiers": {
                t: {
                    "count": bench_verif["tiers"][t]["count"],
                    "pairs_csv_sha256": bench_verif["tiers"][t]["pairs_csv_sha256"],
                    "recipe_json_sha256": bench_verif["tiers"][t]["recipe_json_sha256"],
                }
                for t in TEST_TIERS
            },
        },
        "macro_mean": macro,
        "per_tier": per_tier,
        "eval_peak_vram_gb": max(float(per_tier[t]["eval_peak_vram_gb"]) for t in TEST_TIERS),
        "total_inference_seconds": round(sum(float(per_tier[t]["inference_seconds"]) for t in TEST_TIERS), 4),
        "total_metric_seconds": round(sum(float(per_tier[t]["metric_seconds"]) for t in TEST_TIERS), 4),
        "total_wall_seconds": round(total_wall_sec, 4),
    }
    out_json = method_dir / f"b4_test_{method}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def compile_b4_final_report(
    *,
    output_dir: Path,
    lock_json: Path,
    benchmarks_root: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Cross-verify all 4 methods' CSVs, IDs, checkpoints, FPN hashes, and compute deltas vs Bicubic."""
    lock_config = load_locked_config(lock_json)
    test_ids, manifest_sha = load_manifest_test_ids(manifest_path)
    expected_id_set = set(test_ids)

    methods_data: dict[str, Any] = {}
    for method in ALL_METHODS:
        p = output_dir / method / f"b4_test_{method}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing B4 method summary: {p}")
        methods_data[method] = json.loads(p.read_text(encoding="utf-8"))

    # Verify identical 2,824 IDs across every (method, tier) CSV
    csv_index: dict[str, dict[str, dict[str, Any]]] = {}
    for method in ALL_METHODS:
        csv_index[method] = {}
        for tier_name in TEST_TIERS:
            tier_info = methods_data[method]["per_tier"][tier_name]
            csv_path = Path(tier_info["csv_path"])
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing CSV: {csv_path}")
            actual_csv_sha = sha256_file(csv_path)
            if actual_csv_sha != tier_info["csv_sha256"]:
                raise ValueError(f"CSV SHA mismatch for {method}/{tier_name}")
            with csv_path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            ids = [r["id"] for r in rows]
            if len(ids) != EXPECTED_TEST_COUNT or len(set(ids)) != EXPECTED_TEST_COUNT:
                raise ValueError(f"{method}/{tier_name}: expected {EXPECTED_TEST_COUNT} unique IDs, got {len(ids)}")
            if set(ids) != expected_id_set:
                raise ValueError(f"{method}/{tier_name}: CSV IDs differ from manifest test IDs")
            csv_index[method][tier_name] = {
                "csv_path": str(csv_path),
                "csv_sha256": actual_csv_sha,
                "count": len(rows),
            }

    # Compute deltas vs Bicubic
    bic = methods_data["bicubic"]
    deltas_vs_bicubic: dict[str, Any] = {}
    for method in TRAINABLE_ARCHS:
        m = methods_data[method]
        per_tier_delta = {}
        for t in TEST_TIERS:
            per_tier_delta[t] = {
                "delta_psnr_rgb": m["per_tier"][t]["psnr_rgb_mean"] - bic["per_tier"][t]["psnr_rgb_mean"],
                "delta_ssim_rgb": m["per_tier"][t]["ssim_rgb_mean"] - bic["per_tier"][t]["ssim_rgb_mean"],
                "delta_lpips": m["per_tier"][t]["lpips_mean"] - bic["per_tier"][t]["lpips_mean"],
            }
        deltas_vs_bicubic[method] = {
            "macro_mean": {
                "delta_psnr_rgb": m["macro_mean"]["psnr_rgb_mean"] - bic["macro_mean"]["psnr_rgb_mean"],
                "delta_ssim_rgb": m["macro_mean"]["ssim_rgb_mean"] - bic["macro_mean"]["ssim_rgb_mean"],
                "delta_lpips": m["macro_mean"]["lpips_mean"] - bic["macro_mean"]["lpips_mean"],
            },
            "per_tier": per_tier_delta,
        }

    # Verify PSFRGAN FPN post-eval invariance
    psfr_fpn = methods_data["psfrgan"]["psfrgan_fpn_verification"]
    if not (psfr_fpn and psfr_fpn.get("state_unchanged_post_eval") and psfr_fpn.get("matches_locked_external_fpn_pre_eval")):
        raise AssertionError("PSFRGAN FPN verification failed in final B4 report")

    report = {
        "phase": "B4_final_test_evaluation_official",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "single_official_evaluation_pass": True,
        "locked_config_source": str(lock_json),
        "locked_config_sha256": sha256_file(lock_json),
        "notes_and_provenance": {
            "psfrgan_missing_validation_steps": [7000],
            "psfrgan_selection_note": (
                "PSFRGAN missed periodic validation at step 7,000 due to a mid-run container restart; "
                "PSFRGAN step 21,000 is the best checkpoint among all evaluated validation milestones "
                "({0, 1k..6k, 8k..25k})."
            ),
            "shared_hr_test_ids_note": (
                "All three test tiers (test_mild, test_medium, test_severe) share the exact same 2,824 "
                "unique HR images (split=='test' from data/manifest.csv). Track A previously evaluated "
                "on this exact same 2,824 HR ID set."
            ),
            "no_post_hoc_tuning": (
                "Checkpoints, degradation parameters, and hyperparameters were strictly locked before "
                "opening test_* and remain unchanged after viewing test results."
            ),
        },
        "benchmark_hashes": methods_data["bicubic"]["benchmark_verification"],
        "cross_method_id_verification": {
            "expected_count_per_tier": EXPECTED_TEST_COUNT,
            "all_methods_and_tiers_share_identical_2824_ids": True,
            "manifest_sha256": manifest_sha,
        },
        "locked_checkpoints": {
            arch: {
                "architecture": arch,
                "adaptation_step": methods_data[arch]["model"]["adaptation_step"],
                "checkpoint_path": methods_data[arch]["model"]["checkpoint_path"],
                "checkpoint_sha256": methods_data[arch]["model"]["checkpoint_sha256"],
                "locked_sha256_matches_preflight": (
                    methods_data[arch]["model"]["checkpoint_sha256"]
                    == lock_config["models"][arch]["actual_sha256"]
                ),
            }
            for arch in TRAINABLE_ARCHS
        },
        "psfrgan_fpn_verification": psfr_fpn,
        "methods": {
            method: {
                "device": methods_data[method]["device"],
                "macro_mean": methods_data[method]["macro_mean"],
                "per_tier": methods_data[method]["per_tier"],
                "eval_peak_vram_gb": methods_data[method]["eval_peak_vram_gb"],
                "total_inference_seconds": methods_data[method]["total_inference_seconds"],
                "total_metric_seconds": methods_data[method]["total_metric_seconds"],
                "total_wall_seconds": methods_data[method]["total_wall_seconds"],
                "summary_json": str(output_dir / method / f"b4_test_{method}.json"),
            }
            for method in ALL_METHODS
        },
        "deltas_vs_bicubic": deltas_vs_bicubic,
        "csv_index": csv_index,
    }

    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "b4_final_test_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
