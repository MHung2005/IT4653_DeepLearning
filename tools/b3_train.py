"""Track B Phase B3: Unified 25,000-step fine-tuning engine with validation & guardrails."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from face_sr.candidate_selection import (
    SELECTION_METRIC,
    SELECTION_TOLERANCE,
    TRAINABLE_ARCHS,
    atomic_write_json,
    create_model_candidate_registry,
    merge_candidate_registries,
    sanitize_model_candidate_registry,
    update_model_candidate_registry,
)
from face_sr.degradation import check_pinned_environment, runtime_versions
from face_sr.hifacegan import make_hifacegan
from face_sr.metrics import LPIPSMetric, make_lpips_metric, psnr_rgb, ssim_rgb
from face_sr.pairs import FacePairs
from face_sr.perceptual_loss import VGG19_LAYER_INDICES, VGG19PerceptualLoss
from face_sr.psfrgan import PSFRGANX4, make_psfr_generator, make_psfr_parse
from face_sr.sparnet import make_sparnet
from face_sr.track_b_pairs import TrackBSourcePairs, epoch_permutation
from tools.b1_calibration_and_profile import (
    ARCH_DEFAULTS,
    HiFaceExpMonitor,
    _grad_l2_norm,
    compute_model_state_hashes,
    load_track_a_model,
    sha256_file,
)
from tools.b2_zero_shot_val import (
    DEFAULT_EXPECTED_COUNT,
    VAL_TIERS,
    evaluate_single_val_tier,
    summarize_three_tiers,
    verify_val_only_benchmarks,
)


TOTAL_ADAPTATION_STEPS = 25_000
VAL_INTERVAL_STEPS = 1_000
MAX_CONSECUTIVE_AMP_SKIPS = 3
GRAD_CLIP_MAX_NORM = 1.0
AMP_INIT_SCALE = 1024.0

B3_INITIAL_LRS: dict[str, float] = {
    "sparnet": 1e-4,
    "hifacegan": 5e-5,
    "psfrgan": 1e-4,
}

B3_LAMBDA_PCPS: dict[str, float] = {
    "sparnet": 0.5232924601132359,
    "hifacegan": 0.38304681871216395,
    "psfrgan": 0.14064130695056742,
}

TRACK_A_EXPECTED_STEPS: dict[str, int] = {
    "sparnet": 25_000,
    "hifacegan": 10_000,
    "psfrgan": 10_000,
}


def load_track_b_checkpoint(
    architecture: str,
    checkpoint_path: Path,
    *,
    fpn_checkpoint: Path | None = None,
    upstream: Path | None = None,
    device: torch.device = torch.device("cpu"),
) -> nn.Module:
    """Load a Track B fine-tuned checkpoint (or Step 0 Track A checkpoint) for inference/eval."""
    spec = ARCH_DEFAULTS[architecture]
    resolved_upstream = upstream
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ident = ckpt.get("identity", {})
    model_args = ident.get("model_args") or spec["default_model_args"]

    if architecture == "sparnet":
        model = make_sparnet(resolved_upstream, **model_args)
    elif architecture == "hifacegan":
        model = make_hifacegan(resolved_upstream, **model_args)
    elif architecture == "psfrgan":
        parse_net = make_psfr_parse(resolved_upstream)
        if fpn_checkpoint is not None and Path(fpn_checkpoint).is_file():
            fpn_ckpt = torch.load(fpn_checkpoint, map_location="cpu", weights_only=False)
            parse_net.load_state_dict(fpn_ckpt["model_state"])
        generator = make_psfr_generator(resolved_upstream, **model_args)
        model = PSFRGANX4(parse_net, generator)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    if architecture == "psfrgan":
        model.parse_net.eval()
        for p in model.parse_net.parameters():
            p.requires_grad = False
    return model


def atomic_save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Atomically save PyTorch checkpoint via temporary file then rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
    torch.save(payload, temp_path)
    temp_path.replace(path)


def capture_rng_states(device: torch.device) -> dict[str, Any]:
    """Capture full RNG states across Python, NumPy, CPU PyTorch, and CUDA."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if (device.type == "cuda" and torch.cuda.is_available()) else None
        ),
    }


def restore_rng_states(rng_states: dict[str, Any], device: torch.device) -> None:
    """Restore full RNG states across Python, NumPy, CPU PyTorch, and CUDA."""
    if "python" in rng_states and rng_states["python"] is not None:
        random.setstate(rng_states["python"])
    if "numpy" in rng_states and rng_states["numpy"] is not None:
        np.random.set_state(rng_states["numpy"])
    if "torch_cpu" in rng_states and rng_states["torch_cpu"] is not None:
        cpu_state = rng_states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.cpu().to(torch.uint8)
        torch.set_rng_state(cpu_state)
    if (
        device.type == "cuda"
        and torch.cuda.is_available()
        and "torch_cuda" in rng_states
        and rng_states["torch_cuda"] is not None
    ):
        cuda_states = rng_states["torch_cuda"]
        if isinstance(cuda_states, (list, tuple)):
            cuda_states = [s.cpu().to(torch.uint8) if isinstance(s, torch.Tensor) else s for s in cuda_states]
        elif isinstance(cuda_states, torch.Tensor):
            cuda_states = cuda_states.cpu().to(torch.uint8)
        torch.cuda.set_rng_state_all(cuda_states)


def _state_dicts_equal(sd1: Any, sd2: Any) -> bool:
    """Recursively check structural and tensor bit-exact equality between two state dicts."""
    if type(sd1) is not type(sd2):
        return False
    if isinstance(sd1, dict):
        if set(sd1.keys()) != set(sd2.keys()):
            return False
        return all(_state_dicts_equal(sd1[k], sd2[k]) for k in sd1)
    elif isinstance(sd1, (list, tuple)):
        if len(sd1) != len(sd2):
            return False
        return all(_state_dicts_equal(a, b) for a, b in zip(sd1, sd2))
    elif isinstance(sd1, torch.Tensor):
        return torch.equal(sd1, sd2)
    else:
        return sd1 == sd2


def run_periodic_validation(
    *,
    model: nn.Module,
    architecture: str,
    adaptation_step: int,
    benchmarks_root: Path,
    lpips_metric: LPIPSMetric,
    device: torch.device,
    output_val_json: Path,
    expected_count: int = DEFAULT_EXPECTED_COUNT,
    workers: int = 2,
) -> dict[str, Any]:
    """Run full validation on val256_{mild,medium,severe} during B3 fine-tuning."""
    benchmarks_root = Path(benchmarks_root)
    per_tier: dict[str, dict[str, Any]] = {}
    total_infer_sec = 0.0
    total_metric_sec = 0.0
    total_wall_sec = 0.0

    model.eval()
    if architecture == "psfrgan" and hasattr(model, "parse_net"):
        model.parse_net.eval()

    t_val0 = time.perf_counter()
    for tier_name in VAL_TIERS:
        tier_dir = benchmarks_root / tier_name
        tier_summary, _ = evaluate_single_val_tier(
            tier_name=tier_name,
            bench_dir=tier_dir,
            method=architecture,
            model=model,
            lpips_metric=lpips_metric,
            device=device,
            output_csv=output_val_json.parent / f"{tier_name}_val_latest.csv",
            vis_samples_dir=None,
            vis_ids=set(),
            expected_count=expected_count,
            workers=workers,
        )
        per_tier[tier_name] = tier_summary
        total_infer_sec += float(tier_summary["inference_seconds"])
        total_metric_sec += float(tier_summary["metric_seconds"])
        total_wall_sec += float(tier_summary["wall_seconds"])

    macro = summarize_three_tiers(per_tier)
    eval_peak_vram_gb = max(float(per_tier[t]["eval_peak_vram_gb"]) for t in VAL_TIERS)

    val_record = {
        "phase": "B3_periodic_validation",
        "architecture": architecture,
        "adaptation_step": adaptation_step,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "macro_mean": macro,
        "macro_mean_lpips": macro["selection_score"],
        "macro_mean_psnr_rgb": macro["psnr_rgb_mean"],
        "macro_mean_ssim_rgb": macro["ssim_rgb_mean"],
        "per_tier": per_tier,
        "eval_peak_vram_gb": eval_peak_vram_gb,
        "total_inference_seconds": round(total_infer_sec, 4),
        "total_metric_seconds": round(total_metric_sec, 4),
        "total_eval_wall_seconds": round(total_wall_sec, 4),
        "total_val_wall_seconds": round(time.perf_counter() - t_val0, 4),
    }
    atomic_write_json(output_val_json, val_record)
    return val_record


def train_track_b_model(
    *,
    architecture: str,
    checkpoint: Path,
    fpn_checkpoint: Path | None,
    upstream: Path | None,
    manifest: Path,
    sources: Path,
    source_root: Path,
    benchmarks_root: Path,
    step0_val_json: Path,
    output_dir: Path,
    target_steps: int = TOTAL_ADAPTATION_STEPS,
    val_interval: int = VAL_INTERVAL_STEPS,
    expected_val_count: int = DEFAULT_EXPECTED_COUNT,
    workers: int = 2,
    allow_cpu: bool = False,
    allow_unpinned_env: bool = False,
    untrained_lpips_for_test: bool = False,
    untrained_vgg_for_test: bool = False,
    lpips_metric_override: LPIPSMetric | None = None,
    vgg_loss_override: nn.Module | None = None,
    resume: bool = True,
    step_hook: Callable[[int, nn.Module], None] | None = None,
    commit_callback: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute unified Track B fine-tuning for 1 architecture with stability guards & deterministic resume."""
    if not allow_unpinned_env:
        check_pinned_environment()

    if architecture not in TRAINABLE_ARCHS:
        raise ValueError(f"Unknown architecture: {architecture}")
    if target_steps < 1:
        raise ValueError("target_steps must be positive")

    checkpoint = Path(checkpoint)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not allow_cpu:
        raise RuntimeError(f"CUDA GPU required for {architecture} B3 train; pass --allow-cpu only in tests")

    # Verify frozen validation benchmark paths without touching test_*
    benchmarks_root = Path(benchmarks_root)
    verify_val_only_benchmarks(benchmarks_root, expected_count=expected_val_count, workers=max(workers, 1))

    # Base seed & RNG init
    base_seed = 202611
    perm_seed_base = 2026
    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    random.seed(base_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(base_seed)
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # Initialize model from Track A checkpoint
    model, model_meta = load_track_a_model(
        architecture=architecture,
        checkpoint_path=checkpoint,
        fpn_checkpoint=fpn_checkpoint,
        upstream=upstream,
        device=device,
    )
    init_track_a_step = model_meta["init_step"]
    track_a_sha256 = model_meta["checkpoint_sha256"]
    upstream_commit = model_meta.get("upstream_commit")

    # Initial FPN frozen state verification for PSFRGAN
    fpn_initial_hashes: dict[str, Any] | None = None
    if architecture == "psfrgan":
        if not hasattr(model, "parse_net"):
            raise AssertionError("PSFRGAN missing parse_net")
        if any(p.requires_grad for p in model.parse_net.parameters()):
            raise AssertionError("PSFRGAN parse_net has requires_grad=True")
        model.parse_net.eval()
        fpn_initial_hashes = compute_model_state_hashes(model.parse_net)

    trainable = [p for p in model.parameters() if p.requires_grad]
    init_lr = B3_INITIAL_LRS[architecture]
    lambda_pcp = B3_LAMBDA_PCPS[architecture]

    optimizer = torch.optim.Adam(trainable, lr=init_lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TOTAL_ADAPTATION_STEPS, eta_min=0.1 * init_lr
    )
    try:
        scaler = torch.amp.GradScaler(device.type, enabled=True, init_scale=AMP_INIT_SCALE)
    except Exception:
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=AMP_INIT_SCALE)

    # VGG perceptual loss (frozen FP32)
    if vgg_loss_override is not None:
        vgg_loss = vgg_loss_override
    elif untrained_vgg_for_test:
        try:
            vgg_loss = VGG19PerceptualLoss(
                layer_indices=VGG19_LAYER_INDICES,
                pretrained=False,
            ).to(device)
        except (ImportError, ModuleNotFoundError):
            class _DummyVGG(nn.Module):
                def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                    return (a - b).abs().mean()
            vgg_loss = _DummyVGG().to(device)
    else:
        vgg_loss = VGG19PerceptualLoss(
            layer_indices=VGG19_LAYER_INDICES,
            pretrained=True,
        ).to(device)

    # LPIPS AlexNet metric for validation
    if lpips_metric_override is not None:
        lpips_metric = lpips_metric_override
    elif untrained_lpips_for_test:
        class _DummyLPIPS(nn.Module):
            def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return (a - b).abs().mean(dim=(1, 2, 3), keepdim=True)

        lpips_metric = LPIPSMetric(
            _DummyLPIPS().to(device).eval(),
            device,
            {"library": "dummy", "net": "alex", "version": "0.1", "crop_border": 0},
        )
    else:
        lpips_metric = make_lpips_metric(net="alex", version="0.1", device=device)

    # Prepare dataset
    dataset = TrackBSourcePairs(
        manifest=manifest,
        sources=sources,
        image_root=source_root,
        split="train",
        base_seed=base_seed,
        forced_tier=None,
    )
    num_samples = len(dataset)

    # Initialize Step 0 candidate registry & best.pt if not resuming
    latest_pt_path = output_dir / "latest.pt"
    best_pt_path = output_dir / "best.pt"
    safe_pre_val_path = output_dir / "safe_pre_val.pt"
    best_ref_path = output_dir / "best_reference.json"
    registry_path = output_dir / f"candidate_registry_{architecture}.json"
    log_jsonl_path = output_dir / "train_log.jsonl"

    adaptation_step = 0
    optimizer_steps_completed = 0
    epoch = 0
    offset = 0
    consecutive_skips = 0
    total_skips = 0
    last_sample_id: str | None = None
    last_sample_id_from_ckpt: str | None = None
    resumed_from_checkpoint = False

    if resume and latest_pt_path.is_file():
        # Resume from latest checkpoint
        ckpt = torch.load(latest_pt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        adaptation_step = int(ckpt["adaptation_step"])
        optimizer_steps_completed = int(ckpt.get("optimizer_steps_completed", adaptation_step))
        epoch = int(ckpt["epoch"])
        offset = int(ckpt["offset"])
        consecutive_skips = int(ckpt.get("consecutive_skips", 0))
        total_skips = int(ckpt.get("total_skips", 0))
        last_sample_id = ckpt.get("last_sample_id")
        last_sample_id_from_ckpt = last_sample_id
        restore_rng_states(ckpt.get("rng_states", {}), device)
        resumed_from_checkpoint = True
        latest_sha = sha256_file(latest_pt_path)
        current_lr = float(optimizer.param_groups[0]["lr"])
        resume_provenance = {
            "resumed_from": str(latest_pt_path),
            "latest_checkpoint_sha256": latest_sha,
            "adaptation_step": adaptation_step,
            "optimizer_steps_completed": optimizer_steps_completed,
            "epoch": epoch,
            "offset": offset,
            "scaler_scale": float(scaler.get_scale()),
            "scheduler_state": {
                "last_epoch": scheduler.last_epoch,
                "current_lr": current_lr,
            },
            "last_sample_id": last_sample_id,
            "consecutive_skips": consecutive_skips,
            "total_skips": total_skips,
        }
        atomic_write_json(output_dir / "resume_provenance.json", resume_provenance)
        print(f"[{architecture}] RESUME PROVENANCE:\n{json.dumps(resume_provenance, indent=2)}")
        print(
            f"[{architecture}] Resumed from {latest_pt_path} (SHA: {latest_sha[:16]}...) "
            f"at step={adaptation_step}, epoch={epoch}, offset={offset}, scale={scaler.get_scale()}"
        )
    else:
        # Fresh initialization at Step 0
        step0_payload = json.loads(Path(step0_val_json).read_text(encoding="utf-8"))
        step0_macro = step0_payload["macro_mean"]
        step0_score = float(
            step0_macro.get("selection_score")
            if step0_macro.get("selection_score") is not None
            else step0_macro.get(SELECTION_METRIC, step0_macro.get("lpips_mean"))
        )
        step0_entry = {
            "adaptation_step": 0,
            "step": 0,
            "tag": "step000000_baseline",
            "is_step0_baseline": True,
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": track_a_sha256,
            "init_track_a_step": init_track_a_step,
            "upstream_commit": upstream_commit,
            "fpn_checkpoint": model_meta.get("fpn_checkpoint"),
            "fpn_checkpoint_sha256": model_meta.get("fpn_sha256"),
            "val_json": str(step0_val_json),
            "val_json_sha256": sha256_file(Path(step0_val_json)),
            "macro_mean_lpips": step0_score,
            "macro_mean_psnr_rgb": float(step0_macro["psnr_rgb_mean"]),
            "macro_mean_ssim_rgb": float(step0_macro["ssim_rgb_mean"]),
            "per_tier_means": {
                t: {
                    "psnr_rgb": float(step0_payload["per_tier"][t]["psnr_rgb_mean"]),
                    "ssim_rgb": float(step0_payload["per_tier"][t]["ssim_rgb_mean"]),
                    "lpips": float(step0_payload["per_tier"][t]["lpips_mean"]),
                }
                for t in VAL_TIERS
            },
        }

        # Save Step-0 best.pt
        step0_model_ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        atomic_save_checkpoint(best_pt_path, step0_model_ckpt)
        step0_best_sha = sha256_file(best_pt_path)

        # Write Step-0 candidate registry and best_reference.json
        create_model_candidate_registry(
            architecture=architecture,
            step0_candidate=step0_entry,
            tolerance=SELECTION_TOLERANCE,
            output_path=registry_path,
        )
        best_ref_data = {
            "architecture": architecture,
            "adaptation_step": 0,
            "is_step0_baseline": True,
            "checkpoint_path": str(best_pt_path),
            "checkpoint_sha256": step0_best_sha,
            "source_track_a_checkpoint": str(checkpoint),
            "source_track_a_sha256": track_a_sha256,
            "init_track_a_step": init_track_a_step,
            "upstream_commit": upstream_commit,
            "macro_mean_lpips": step0_score,
            "macro_mean_psnr_rgb": step0_entry["macro_mean_psnr_rgb"],
            "macro_mean_ssim_rgb": step0_entry["macro_mean_ssim_rgb"],
            "selection_tolerance": SELECTION_TOLERANCE,
        }
        atomic_write_json(best_ref_path, best_ref_data)

    def _build_checkpoint_payload() -> dict[str, Any]:
        return {
            "architecture": architecture,
            "adaptation_step": adaptation_step,
            "optimizer_steps_completed": optimizer_steps_completed,
            "epoch": epoch,
            "offset": offset,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "consecutive_skips": consecutive_skips,
            "total_skips": total_skips,
            "base_seed": base_seed,
            "perm_seed_base": perm_seed_base,
            "last_sample_id": last_sample_id,
            "rng_states": capture_rng_states(device),
            "identity": {
                "model": f"{ARCH_DEFAULTS[architecture]['expected_model']}",
                "architecture": architecture,
                "model_args": model_meta["model_args"],
                "upstream_commit": upstream_commit,
                "init_track_a_step": init_track_a_step,
                "track_a_checkpoint_sha256": track_a_sha256,
                "track_b": {
                    "phase": "B3_fine_tuning",
                    "adaptation_step": adaptation_step,
                    "optimizer_steps_completed": optimizer_steps_completed,
                    "lambda_pcp": lambda_pcp,
                    "lr": init_lr,
                    "cosine_t_max": TOTAL_ADAPTATION_STEPS,
                    "cosine_eta_min": 0.1 * init_lr,
                    "grad_clip": GRAD_CLIP_MAX_NORM,
                    "amp_init_scale": AMP_INIT_SCALE,
                },
            },
        }

    # Save initial latest.pt if not resumed
    if not resumed_from_checkpoint:
        atomic_save_checkpoint(latest_pt_path, _build_checkpoint_payload())

    # Attach HiFaceGAN monitor
    monitor = HiFaceExpMonitor()
    status = "OK"
    halt_reason: str | None = None
    step_times: list[float] = []

    model.train()
    if architecture == "psfrgan":
        model.parse_net.eval()

    log_stream = log_jsonl_path.open("a", encoding="utf-8")
    t_train0 = time.perf_counter()

    try:
        with monitor.attach(architecture == "hifacegan"):
            while optimizer_steps_completed < target_steps:
                order = epoch_permutation(num_samples, epoch=epoch, perm_seed_base=perm_seed_base)
                if offset >= len(order):
                    epoch += 1
                    offset = 0
                    continue

                sample_idx = order[offset]
                sample = dataset.get_sample(sample_idx, epoch=epoch)
                sample_id = str(sample["id"])
                tier = str(sample["tier"])
                last_sample_id = sample_id

                if resumed_from_checkpoint and last_sample_id_from_ckpt is not None:
                    print(
                        f"[{architecture}] Resume verifying sample at epoch={epoch}, offset={offset}: "
                        f"current sample_id='{sample_id}', checkpoint last_sample_id='{last_sample_id_from_ckpt}'",
                        flush=True,
                    )
                    resumed_from_checkpoint = False

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0_step = time.monotonic()

                lr_t = sample["lr"].unsqueeze(0).to(device, non_blocking=True)
                hr_t = sample["hr"].unsqueeze(0).to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    sr_t = model(lr_t)

                # Guard 1: output finite check
                if not torch.isfinite(sr_t).all():
                    status = "HALTED_NONFINITE_OUTPUT"
                    halt_reason = f"Non-finite generator output at adaptation step {adaptation_step + 1} ({sample_id})"
                    break

                loss_l1 = F.l1_loss(sr_t.float(), hr_t.float())
                loss_pcp_raw = vgg_loss(sr_t, hr_t)
                loss_pcp_weighted = lambda_pcp * loss_pcp_raw
                loss_total = loss_l1 + loss_pcp_weighted

                # Guard 2: loss finite check
                if not (
                    torch.isfinite(loss_l1)
                    and torch.isfinite(loss_pcp_raw)
                    and torch.isfinite(loss_total)
                ):
                    status = "HALTED_NONFINITE_LOSS"
                    halt_reason = f"Non-finite loss at adaptation step {adaptation_step + 1} ({sample_id})"
                    break

                scaler.scale(loss_total).backward()
                if step_hook is not None:
                    step_hook(adaptation_step + 1, model)

                scaler.unscale_(optimizer)
                grad_norm_pre_clip, nonfinite_grad = _grad_l2_norm(trainable)
                grad_finite = (not nonfinite_grad) and math.isfinite(grad_norm_pre_clip)

                prev_scale = float(scaler.get_scale())

                if not grad_finite:
                    # Non-finite gradient: AMP overflow recovery path
                    # Do NOT clip non-finite gradients
                    params_snapshot = [p.detach().clone() for p in trainable]
                    opt_state_before = copy.deepcopy(optimizer.state_dict())
                    sched_state_before = copy.deepcopy(scheduler.state_dict())

                    # Flag inf on devices if not already marked so scaler.step skips optimizer
                    if id(optimizer) in getattr(scaler, "_per_optimizer_states", {}):
                        for dev in scaler._per_optimizer_states[id(optimizer)].get("found_inf_per_device", {}):
                            scaler._per_optimizer_states[id(optimizer)]["found_inf_per_device"][dev] = torch.tensor(1.0, device=dev)

                    scaler.step(optimizer)
                    scaler.update()
                    new_scale = float(scaler.get_scale())

                    # Assert bit-exact invariants on overflow
                    assert new_scale < prev_scale, (
                        f"Expected scaler scale decrease on overflow, got prev={prev_scale}, new={new_scale}"
                    )
                    for p_now, p_snap in zip(trainable, params_snapshot):
                        assert torch.equal(p_now, p_snap), "Model parameters mutated during AMP overflow skip!"
                    assert _state_dicts_equal(
                        optimizer.state_dict(), opt_state_before
                    ), "Optimizer state mutated during AMP overflow skip!"
                    assert _state_dicts_equal(
                        scheduler.state_dict(), sched_state_before
                    ), "Scheduler state mutated during AMP overflow skip!"

                    total_skips += 1
                    consecutive_skips += 1
                    skipped_offset = offset
                    offset += 1  # Advance data cursor to skip this batch
                    optimizer.zero_grad(set_to_none=True)

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt_step = time.monotonic() - t0_step
                    step_times.append(dt_step)
                    cur_peak_vram = (
                        torch.cuda.max_memory_allocated(device) / (1024**3)
                        if device.type == "cuda"
                        else 0.0
                    )

                    log_entry = {
                        "step": adaptation_step,
                        "adaptation_step": adaptation_step,
                        "optimizer_steps_completed": optimizer_steps_completed,
                        "epoch": epoch,
                        "offset": skipped_offset,
                        "sample_id": sample_id,
                        "tier": tier,
                        "loss_l1": round(float(loss_l1.item()), 6),
                        "loss_pcp_raw": round(float(loss_pcp_raw.item()), 6),
                        "loss_pcp_weighted": round(float(loss_pcp_weighted.item()), 6),
                        "loss_total": round(float(loss_total.item()), 6),
                        "grad_norm_pre_clip": None,
                        "grad_clipped": False,
                        "grad_finite": False,
                        "amp_scale_before": prev_scale,
                        "amp_scale_after": new_scale,
                        "optimizer_step_skipped": True,
                        "optimizer_step_executed": False,
                        "consecutive_skips": consecutive_skips,
                        "total_skips": total_skips,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "seconds": round(dt_step, 4),
                        "peak_vram_gb": round(cur_peak_vram, 4),
                    }
                    log_stream.write(json.dumps(log_entry) + "\n")
                    log_stream.flush()

                    print(
                        f"[{architecture}] AMP OVERFLOW SKIPPED: sample {sample_id} ({tier}) at epoch={epoch}, "
                        f"offset={skipped_offset} | scale {prev_scale:.0f} -> {new_scale:.0f} | "
                        f"consecutive_skips={consecutive_skips}, total_skips={total_skips}",
                        flush=True,
                    )

                    # Save latest.pt atomically immediately after AMP skip
                    atomic_save_checkpoint(latest_pt_path, _build_checkpoint_payload())
                    if commit_callback is not None:
                        commit_callback()

                    # Guardrail: Halt at 3 consecutive skips
                    if consecutive_skips >= MAX_CONSECUTIVE_AMP_SKIPS:
                        status = "HALTED_CONSECUTIVE_AMP_SKIPS"
                        halt_reason = f"Reached {consecutive_skips} consecutive AMP skips at sample {sample_id}"
                        break

                    # Guardrail: Scale floor
                    if new_scale < 1.0:
                        status = "HALTED_AMP_SCALE_BELOW_ONE"
                        halt_reason = f"AMP scale dropped below 1.0 ({new_scale}) at sample {sample_id}"
                        break

                    continue

                # Finite gradient path:
                grad_clipped = bool(grad_norm_pre_clip > GRAD_CLIP_MAX_NORM)
                torch.nn.utils.clip_grad_norm_(
                    trainable, max_norm=GRAD_CLIP_MAX_NORM, error_if_nonfinite=False
                )

                scaler.step(optimizer)
                scaler.update()
                new_scale = float(scaler.get_scale())
                skipped = new_scale < prev_scale

                current_lr = float(optimizer.param_groups[0]["lr"])

                if skipped:
                    # In case scaler.step found inf during internal check
                    total_skips += 1
                    consecutive_skips += 1
                    skipped_offset = offset
                    offset += 1
                    optimizer.zero_grad(set_to_none=True)

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt_step = time.monotonic() - t0_step
                    step_times.append(dt_step)
                    cur_peak_vram = (
                        torch.cuda.max_memory_allocated(device) / (1024**3)
                        if device.type == "cuda"
                        else 0.0
                    )

                    log_entry = {
                        "step": adaptation_step,
                        "adaptation_step": adaptation_step,
                        "optimizer_steps_completed": optimizer_steps_completed,
                        "epoch": epoch,
                        "offset": skipped_offset,
                        "sample_id": sample_id,
                        "tier": tier,
                        "loss_l1": round(float(loss_l1.item()), 6),
                        "loss_pcp_raw": round(float(loss_pcp_raw.item()), 6),
                        "loss_pcp_weighted": round(float(loss_pcp_weighted.item()), 6),
                        "loss_total": round(float(loss_total.item()), 6),
                        "grad_norm_pre_clip": round(grad_norm_pre_clip, 6),
                        "grad_clipped": grad_clipped,
                        "grad_finite": True,
                        "amp_scale_before": prev_scale,
                        "amp_scale_after": new_scale,
                        "optimizer_step_skipped": True,
                        "optimizer_step_executed": False,
                        "consecutive_skips": consecutive_skips,
                        "total_skips": total_skips,
                        "lr": current_lr,
                        "seconds": round(dt_step, 4),
                        "peak_vram_gb": round(cur_peak_vram, 4),
                    }
                    log_stream.write(json.dumps(log_entry) + "\n")
                    log_stream.flush()

                    print(
                        f"[{architecture}] AMP OVERFLOW SKIPPED: sample {sample_id} ({tier}) at epoch={epoch}, "
                        f"offset={skipped_offset} | scale {prev_scale:.0f} -> {new_scale:.0f} | "
                        f"consecutive_skips={consecutive_skips}, total_skips={total_skips}",
                        flush=True,
                    )

                    atomic_save_checkpoint(latest_pt_path, _build_checkpoint_payload())
                    if commit_callback is not None:
                        commit_callback()

                    if consecutive_skips >= MAX_CONSECUTIVE_AMP_SKIPS:
                        status = "HALTED_CONSECUTIVE_AMP_SKIPS"
                        halt_reason = f"Reached {consecutive_skips} consecutive AMP skips at sample {sample_id}"
                        break
                    if new_scale < 1.0:
                        status = "HALTED_AMP_SCALE_BELOW_ONE"
                        halt_reason = f"AMP scale dropped below 1.0 ({new_scale}) at sample {sample_id}"
                        break
                    continue

                # Finite optimizer update executed successfully:
                consecutive_skips = 0  # reset on finite step!
                scheduler.step()
                optimizer_steps_completed += 1
                adaptation_step += 1
                offset += 1

                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_step = time.monotonic() - t0_step
                step_times.append(dt_step)
                cur_peak_vram = (
                    torch.cuda.max_memory_allocated(device) / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )

                log_entry = {
                    "step": adaptation_step,
                    "adaptation_step": adaptation_step,
                    "optimizer_steps_completed": optimizer_steps_completed,
                    "epoch": epoch,
                    "offset": offset - 1,
                    "sample_id": sample_id,
                    "tier": tier,
                    "loss_l1": round(float(loss_l1.item()), 6),
                    "loss_pcp_raw": round(float(loss_pcp_raw.item()), 6),
                    "loss_pcp_weighted": round(float(loss_pcp_weighted.item()), 6),
                    "loss_total": round(float(loss_total.item()), 6),
                    "grad_norm_pre_clip": round(grad_norm_pre_clip, 6),
                    "grad_clipped": grad_clipped,
                    "grad_finite": True,
                    "amp_scale_before": prev_scale,
                    "amp_scale_after": new_scale,
                    "optimizer_step_skipped": False,
                    "optimizer_step_executed": True,
                    "consecutive_skips": consecutive_skips,
                    "lr": current_lr,
                    "seconds": round(dt_step, 4),
                    "peak_vram_gb": round(cur_peak_vram, 4),
                }
                log_stream.write(json.dumps(log_entry) + "\n")
                if optimizer_steps_completed % 20 == 0:
                    log_stream.flush()

                # Guard 4: HiFaceGAN exp check
                if architecture == "hifacegan" and monitor.exp_nonfinite_elems > 0:
                    status = "HALTED_HIFACE_LIP2D_EXP_OVERFLOW"
                    halt_reason = (
                        f"lip2d exp produced non-finite elements at step {adaptation_step}"
                    )
                    break

                # Periodic console logging & checkpointing
                if optimizer_steps_completed % 100 == 0:
                    print(
                        f"[{architecture}] step {optimizer_steps_completed}/{target_steps} | "
                        f"loss={log_entry['loss_total']:.4f} (l1={log_entry['loss_l1']:.4f}, pcp={log_entry['loss_pcp_raw']:.4f}) | "
                        f"gnorm={log_entry['grad_norm_pre_clip']:.3f} | lr={current_lr:.2e} | "
                        f"amp={new_scale:.0f} | dt={dt_step:.3f}s",
                        flush=True,
                    )
                    atomic_save_checkpoint(latest_pt_path, _build_checkpoint_payload())
                    if optimizer_steps_completed % 500 == 0 and commit_callback is not None:
                        commit_callback()

                # Periodic Validation Gate
                if optimizer_steps_completed % val_interval == 0:
                    print(f"[{architecture}] Starting validation at adaptation_step={adaptation_step} ...", flush=True)

                    # Save safe_pre_val.pt immediately before validation
                    atomic_save_checkpoint(safe_pre_val_path, _build_checkpoint_payload())

                    # Verify PSFRGAN FPN frozen hash before validation
                    if architecture == "psfrgan":
                        fpn_pre_val = compute_model_state_hashes(model.parse_net)
                        if fpn_pre_val != fpn_initial_hashes:
                            raise AssertionError(f"PSFRGAN FPN mutated prior to val at step {adaptation_step}")

                    val_json_path = output_dir / f"val_step_{adaptation_step:06d}.json"
                    val_rec = run_periodic_validation(
                        model=model,
                        architecture=architecture,
                        adaptation_step=adaptation_step,
                        benchmarks_root=benchmarks_root,
                        lpips_metric=lpips_metric,
                        device=device,
                        output_val_json=val_json_path,
                        expected_count=expected_val_count,
                        workers=workers,
                    )

                    # Update Candidate Registry
                    candidate_entry = {
                        "adaptation_step": adaptation_step,
                        "step": adaptation_step,
                        "tag": f"step{adaptation_step:06d}",
                        "is_step0_baseline": False,
                        "checkpoint_path": str(output_dir / "best.pt"),  # will point to best if won
                        "val_json": str(val_json_path),
                        "val_json_sha256": sha256_file(val_json_path),
                        "macro_mean_lpips": val_rec["macro_mean_lpips"],
                        "macro_mean_psnr_rgb": val_rec["macro_mean_psnr_rgb"],
                        "macro_mean_ssim_rgb": val_rec["macro_mean_ssim_rgb"],
                        "per_tier_means": {
                            t: {
                                "psnr_rgb": float(val_rec["per_tier"][t]["psnr_rgb_mean"]),
                                "ssim_rgb": float(val_rec["per_tier"][t]["ssim_rgb_mean"]),
                                "lpips": float(val_rec["per_tier"][t]["lpips_mean"]),
                            }
                            for t in VAL_TIERS
                        },
                    }
                    reg, new_won, decision_reason = update_model_candidate_registry(
                        registry_path=registry_path,
                        new_candidate=candidate_entry,
                        tolerance=SELECTION_TOLERANCE,
                    )

                    print(
                        f"[{architecture}] Val step {adaptation_step}: "
                        f"macro_LPIPS={val_rec['macro_mean_lpips']:.4f} (best={reg['best_candidate']['macro_mean_lpips']:.4f}) | "
                        f"new_won={new_won} ({decision_reason})",
                        flush=True,
                    )

                    if new_won:
                        # Save new best.pt and best_reference.json
                        atomic_save_checkpoint(best_pt_path, _build_checkpoint_payload())
                        best_sha = sha256_file(best_pt_path)
                        best_ref_data = {
                            "architecture": architecture,
                            "adaptation_step": adaptation_step,
                            "is_step0_baseline": False,
                            "checkpoint_path": str(best_pt_path),
                            "checkpoint_sha256": best_sha,
                            "source_track_a_checkpoint": str(checkpoint),
                            "source_track_a_sha256": track_a_sha256,
                            "init_track_a_step": init_track_a_step,
                            "upstream_commit": upstream_commit,
                            "macro_mean_lpips": val_rec["macro_mean_lpips"],
                            "macro_mean_psnr_rgb": val_rec["macro_mean_psnr_rgb"],
                            "macro_mean_ssim_rgb": val_rec["macro_mean_ssim_rgb"],
                            "selection_tolerance": SELECTION_TOLERANCE,
                            "decision_reason": decision_reason,
                        }
                        atomic_write_json(best_ref_path, best_ref_data)

                    # Verify PSFRGAN FPN frozen hash after validation
                    if architecture == "psfrgan":
                        fpn_post_val = compute_model_state_hashes(model.parse_net)
                        if fpn_post_val != fpn_initial_hashes:
                            raise AssertionError(f"PSFRGAN FPN mutated during val at step {adaptation_step}")

                    # Restore train mode
                    model.train()
                    if architecture == "psfrgan":
                        model.parse_net.eval()

                    # Save latest.pt after validation
                    atomic_save_checkpoint(latest_pt_path, _build_checkpoint_payload())
                    if commit_callback is not None:
                        commit_callback()
    finally:
        log_stream.close()

    total_wall_time = time.perf_counter() - t_train0

    # Final save of latest.pt
    atomic_save_checkpoint(latest_pt_path, _build_checkpoint_payload())

    if optimizer_steps_completed >= target_steps:
        status = "COMPLETED"

    # Verify best.pt exists, readable and inference loadable
    best_ref = json.loads(best_ref_path.read_text(encoding="utf-8"))
    best_sha = sha256_file(best_pt_path)
    if best_ref["checkpoint_sha256"] != best_sha:
        raise ValueError(
            f"best.pt sha mismatch: ref={best_ref['checkpoint_sha256']}, actual={best_sha}"
        )

    # Sanitize candidate registry with verified best.pt sha
    sanitize_model_candidate_registry(
        registry_path,
        best_pt_path=best_pt_path,
        best_sha256=best_sha,
    )

    # Reload test
    test_model = load_track_b_checkpoint(
        architecture=architecture,
        checkpoint_path=best_pt_path,
        fpn_checkpoint=fpn_checkpoint,
        upstream=upstream,
        device=device,
    )
    test_model.eval()
    with torch.inference_mode():
        dummy_out = test_model(torch.zeros(1, 3, 128, 128, device=device))
    if dummy_out.shape != (1, 3, 512, 512) or not torch.isfinite(dummy_out).all():
        raise FloatingPointError("Reloaded best.pt failed dummy inference check")

    # PSFRGAN final FPN verification
    psfrgan_fpn_verif: dict[str, Any] | None = None
    if architecture == "psfrgan":
        fpn_final = compute_model_state_hashes(model.parse_net)
        psfrgan_fpn_verif = {
            "fpn_initial_hashes": fpn_initial_hashes,
            "fpn_final_hashes": fpn_final,
            "state_unchanged": fpn_initial_hashes == fpn_final,
            "all_requires_grad_false": all(not p.requires_grad for p in model.parse_net.parameters()),
            "eval_mode_preserved": not model.parse_net.training,
        }
        if not (psfrgan_fpn_verif["state_unchanged"] and psfrgan_fpn_verif["all_requires_grad_false"]):
            raise AssertionError("PSFRGAN FPN invariant failed at end of B3 fine-tuning")

    final_reg = json.loads(registry_path.read_text(encoding="utf-8"))

    summary: dict[str, Any] = {
        "architecture": architecture,
        "phase": "B3_fine_tuning",
        "status": status,
        "halt_reason": halt_reason,
        "adaptation_steps_completed": adaptation_step,
        "optimizer_steps_completed": optimizer_steps_completed,
        "total_skips": total_skips,
        "target_steps": target_steps,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "runtime_versions": runtime_versions(),
        "init_track_a_step": init_track_a_step,
        "track_a_checkpoint_sha256": track_a_sha256,
        "lambda_pcp": lambda_pcp,
        "lr": init_lr,
        "best_candidate": final_reg["best_candidate"],
        "step0_baseline": final_reg["step0_baseline"],
        "num_candidates_registered": len(final_reg["candidates"]),
        "best_checkpoint_path": str(best_pt_path),
        "best_checkpoint_sha256": best_sha,
        "latest_checkpoint_path": str(latest_pt_path),
        "latest_checkpoint_sha256": sha256_file(latest_pt_path),
        "total_wall_seconds": round(total_wall_time, 2),
        "total_wall_hours": round(total_wall_time / 3600.0, 4),
        "average_step_seconds": round(float(np.mean(step_times)), 4) if step_times else None,
        "median_step_seconds": round(float(np.median(step_times)), 4) if step_times else None,
        "hifacegan_lip2d_monitor": monitor.summary() if architecture == "hifacegan" else None,
        "psfrgan_fpn_verification": psfrgan_fpn_verif,
        "guardrails": {
            "test_inference": 0,
            "test_metrics": 0,
            "test_visuals": 0,
            "ffhq_used": False,
            "gan_discriminator_used": False,
        },
    }
    atomic_write_json(output_dir / "training_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track B Phase B3 Unified Fine-tuning Engine")
    parser.add_argument("--architecture", required=True, choices=list(TRAINABLE_ARCHS))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fpn-checkpoint", type=Path, default=None)
    parser.add_argument("--upstream", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--benchmarks-root", type=Path, required=True)
    parser.add_argument("--step0-val-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-steps", type=int, default=TOTAL_ADAPTATION_STEPS)
    parser.add_argument("--val-interval", type=int, default=VAL_INTERVAL_STEPS)
    parser.add_argument("--expected-val-count", type=int, default=DEFAULT_EXPECTED_COUNT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--allow-unpinned-env", action="store_true")
    parser.add_argument("--untrained-lpips-for-test", action="store_true")
    parser.add_argument("--untrained-vgg-for-test", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    summary = train_track_b_model(
        architecture=args.architecture,
        checkpoint=args.checkpoint,
        fpn_checkpoint=args.fpn_checkpoint,
        upstream=args.upstream,
        manifest=args.manifest,
        sources=args.sources,
        source_root=args.source_root,
        benchmarks_root=args.benchmarks_root,
        step0_val_json=args.step0_val_json,
        output_dir=args.output_dir,
        target_steps=args.target_steps,
        val_interval=args.val_interval,
        expected_val_count=args.expected_val_count,
        workers=args.workers,
        allow_cpu=args.allow_cpu,
        allow_unpinned_env=args.allow_unpinned_env,
        untrained_lpips_for_test=args.untrained_lpips_for_test,
        untrained_vgg_for_test=args.untrained_vgg_for_test,
        resume=not args.no_resume,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "hifacegan_lip2d_monitor"}, indent=2))


if __name__ == "__main__":
    main()
