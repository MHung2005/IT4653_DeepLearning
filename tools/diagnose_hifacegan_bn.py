"""Local CLI to reproduce the HiFaceGAN BatchNorm diagnostics and recalibration on val256."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import contextlib
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from face_sr.evaluation import evaluate_sample
from face_sr.hifacegan import make_hifacegan, per_image_batchnorm
from face_sr.metrics import dark_brightness_metrics, make_lpips_metric
from face_sr.pairs import FacePairs
from face_sr.track_b_pairs import TrackBSourcePairs, epoch_permutation


VAL_TIERS = ("val256_mild", "val256_medium", "val256_severe")

_METRIC_KEYS = (
    "psnr_rgb_mean",
    "ssim_rgb_mean",
    "lpips_mean",
    "global_dy_mean",
    "global_dy_255_mean",
    "global_abs_dy_mean",
    "global_abs_dy_255_mean",
    "dark_lt02_dy_mean",
    "dark_lt02_dy_255_mean",
    "dark_lt02_abs_dy_mean",
    "dark_lt02_abs_dy_255_mean",
    "dark_lt02_pred_mean",
    "dark_lt02_hr_mean",
    "dark_p20_dy_mean",
    "dark_p20_dy_255_mean",
    "dark_p20_abs_dy_mean",
    "dark_p20_abs_dy_255_mean",
)

_DELTA_KEYS = (
    "psnr_rgb_mean",
    "ssim_rgb_mean",
    "lpips_mean",
    "global_dy_mean",
    "global_abs_dy_mean",
    "dark_lt02_dy_mean",
    "dark_lt02_dy_255_mean",
    "dark_lt02_abs_dy_mean",
    "dark_lt02_abs_dy_255_mean",
    "dark_p20_dy_mean",
    "dark_p20_dy_255_mean",
    "dark_p20_abs_dy_mean",
    "dark_p20_abs_dy_255_mean",
)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Yêu cầu CUDA nhưng môi trường hiện tại không có GPU CUDA.")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device option: {device_arg!r}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    if state_dict and all(k.startswith("module.") for k in state_dict):
        return {k[len("module."):]: v for k, v in state_dict.items()}
    return dict(state_dict)


def _mean_or_none(values: list[float]) -> float | None:
    finite = [float(v) for v in values if not np.isnan(v)]
    if not finite:
        return None
    return float(statistics.fmean(finite))


def _load_model_from_checkpoint(
    ckpt_path: Path,
    *,
    device: torch.device,
    model_factory: Callable[..., nn.Module] | None = None,
) -> tuple[nn.Module, dict[str, Any], dict[str, torch.Tensor]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state" not in ckpt:
        raise ValueError(f"Invalid checkpoint dictionary in {ckpt_path}")
    identity = ckpt.get("identity") or {}
    model_args = dict(identity.get("model_args") or {})
    factory = model_factory or (lambda **kwargs: make_hifacegan(None, **kwargs))
    model = factory(**model_args)
    model.load_state_dict(_strip_module_prefix(ckpt["model_state"]), strict=True)
    model.to(device).eval()
    pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return model, ckpt, pre_state


def recalibrate_hifacegan_bn(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Recompute only BatchNorm running stats via cumulative moving average.

    Keeps the entire model in eval mode so non-BN buffers (e.g., spectral_norm u/v)
    and all learnable parameters stay bit-exact unchanged.
    """
    bn_modules = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bn_modules:
        raise ValueError("Model has no BatchNorm layers to recalibrate")

    bn_buffer_keys: set[str] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            prefix = f"{mod_name}." if mod_name else ""
            for bname in ("running_mean", "running_var", "num_batches_tracked"):
                bn_buffer_keys.add(f"{prefix}{bname}")

    pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()
    orig_momentums = [m.momentum for m in bn_modules]
    for mod in bn_modules:
        mod.reset_running_stats()
        mod.train()

    tier_counts: dict[str, int] = {"clean": 0, "mild": 0, "medium": 0, "severe": 0}
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                cma_mom = 1.0 / float(batch_idx + 1)
                for mod in bn_modules:
                    mod.momentum = cma_mom
                lr_batch = batch["lr"].to(device, non_blocking=(device.type == "cuda"))
                _ = model(lr_batch)
                for tier in batch.get("tier", []):
                    key = str(tier)
                    tier_counts[key] = tier_counts.get(key, 0) + 1
        if device.type == "cuda":
            torch.cuda.synchronize()
    finally:
        for mod, orig_m in zip(bn_modules, orig_momentums):
            mod.momentum = orig_m
            mod.eval()
        model.eval()

    recal_seconds = time.perf_counter() - t0
    post_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    changed_non_bn: list[str] = []
    changed_bn: list[str] = []
    bn_max_mean_diff = 0.0
    bn_max_var_diff = 0.0
    for key, pre_tensor in pre_state.items():
        post_tensor = post_state[key]
        if key in bn_buffer_keys:
            if not torch.isfinite(post_tensor).all():
                raise FloatingPointError(f"Non-finite BN buffer after recalibration: {key}")
            if not torch.equal(pre_tensor, post_tensor):
                changed_bn.append(key)
                diff_max = float((post_tensor.float() - pre_tensor.float()).abs().max().item())
                if key.endswith("running_mean"):
                    bn_max_mean_diff = max(bn_max_mean_diff, diff_max)
                elif key.endswith("running_var"):
                    bn_max_var_diff = max(bn_max_var_diff, diff_max)
        elif not torch.equal(pre_tensor, post_tensor):
            changed_non_bn.append(key)

    if changed_non_bn:
        raise AssertionError(
            f"Non-BN weights/buffers mutated during BN recalibration: {changed_non_bn[:10]}"
        )

    return {
        "post_state": post_state,
        "bn_layers_updated": len(bn_modules),
        "bn_buffers_changed": len(changed_bn),
        "non_bn_weights_or_buffers_changed": len(changed_non_bn),
        "bn_max_running_mean_abs_diff": round(bn_max_mean_diff, 6),
        "bn_max_running_var_abs_diff": round(bn_max_var_diff, 6),
        "tier_counts": tier_counts,
        "recal_seconds": round(recal_seconds, 2),
    }


def _evaluate_val256(
    benchmarks_root: Path,
    *,
    model: nn.Module | None,
    device: torch.device,
    lpips_metric: Any | None,
    use_per_image_bn: bool = False,
    tag: str = "eval",
    workers: int = 2,
    expected_count: int = 256,
) -> dict[str, Any]:
    non_bn_modules: list[tuple[str, nn.Module]] = []
    if model is not None:
        non_bn_modules = [
            (name, mod)
            for name, mod in model.named_modules()
            if not isinstance(mod, nn.modules.batchnorm._BatchNorm)
        ]

    def _assert_non_bn_eval() -> None:
        for name, mod in non_bn_modules:
            if mod.training:
                raise AssertionError(f"Non-BN module '{name}' is NOT in eval() mode")

    per_tier: dict[str, dict[str, Any]] = {}
    ctx = per_image_batchnorm(model) if (model is not None and use_per_image_bn) else contextlib.nullcontext()
    with ctx:
        if model is not None:
            _assert_non_bn_eval()
        for tier_name in VAL_TIERS:
            tier_dir = benchmarks_root / tier_name
            if not tier_dir.is_dir():
                raise FileNotFoundError(f"Validation tier directory not found: {tier_dir}")
            ds = FacePairs(tier_dir, split="val")
            if expected_count > 0 and len(ds) != expected_count:
                raise AssertionError(
                    f"Expected {expected_count} val images in {tier_name}, got {len(ds)}"
                )
            loader = DataLoader(
                ds,
                batch_size=1,
                shuffle=False,
                num_workers=workers,
                pin_memory=(device.type == "cuda"),
            )
            psnrs: list[float] = []
            ssims: list[float] = []
            lpipss: list[float] = []
            g_dys: list[float] = []
            g_abs: list[float] = []
            d02_dys: list[float] = []
            d02_abs: list[float] = []
            d02_preds: list[float] = []
            d02_hrs: list[float] = []
            dp20_dys: list[float] = []
            dp20_abs: list[float] = []

            with torch.inference_mode():
                for sample in loader:
                    sid = str(sample["id"][0])
                    scored = evaluate_sample(
                        sample["lr"][0],
                        sample["hr"][0],
                        model=model,
                        device=device,
                        sample_id=f"{tier_name} {sid}",
                        lpips_metric=lpips_metric,
                        non_blocking=(device.type == "cuda"),
                        allow_perfect_psnr=True,
                    )
                    psnrs.append(float(scored.metrics["psnr_rgb"]))
                    ssims.append(float(scored.metrics["ssim_rgb"]))
                    if "lpips" in scored.metrics:
                        lpipss.append(float(scored.metrics["lpips"]))

                    dm = dark_brightness_metrics(scored.prediction, scored.target)
                    g_dys.append(float(dm["global_dy"]))
                    g_abs.append(float(dm["global_abs_dy"]))
                    if not np.isnan(dm["dark_lt02_dy"]):
                        d02_dys.append(float(dm["dark_lt02_dy"]))
                        d02_abs.append(float(dm["dark_lt02_abs_dy"]))
                        d02_preds.append(float(dm["dark_lt02_pred_mean"]))
                        d02_hrs.append(float(dm["dark_lt02_hr_mean"]))
                    dp20_dys.append(float(dm["dark_p20_dy"]))
                    dp20_abs.append(float(dm["dark_p20_abs_dy"]))

            if model is not None:
                _assert_non_bn_eval()

            g_dy_mean = _mean_or_none(g_dys)
            g_abs_mean = _mean_or_none(g_abs)
            d02_dy_mean = _mean_or_none(d02_dys)
            d02_abs_mean = _mean_or_none(d02_abs)
            dp20_dy_mean = _mean_or_none(dp20_dys)
            dp20_abs_mean = _mean_or_none(dp20_abs)

            per_tier[tier_name] = {
                "count": len(psnrs),
                "psnr_rgb_mean": _mean_or_none(psnrs),
                "ssim_rgb_mean": _mean_or_none(ssims),
                "lpips_mean": _mean_or_none(lpipss),
                "global_dy_mean": g_dy_mean,
                "global_dy_255_mean": g_dy_mean * 255.0 if g_dy_mean is not None else None,
                "global_abs_dy_mean": g_abs_mean,
                "global_abs_dy_255_mean": g_abs_mean * 255.0 if g_abs_mean is not None else None,
                "dark_lt02_dy_mean": d02_dy_mean,
                "dark_lt02_dy_255_mean": d02_dy_mean * 255.0 if d02_dy_mean is not None else None,
                "dark_lt02_abs_dy_mean": d02_abs_mean,
                "dark_lt02_abs_dy_255_mean": d02_abs_mean * 255.0 if d02_abs_mean is not None else None,
                "dark_lt02_pred_mean": _mean_or_none(d02_preds),
                "dark_lt02_hr_mean": _mean_or_none(d02_hrs),
                "dark_p20_dy_mean": dp20_dy_mean,
                "dark_p20_dy_255_mean": dp20_dy_mean * 255.0 if dp20_dy_mean is not None else None,
                "dark_p20_abs_dy_mean": dp20_abs_mean,
                "dark_p20_abs_dy_255_mean": dp20_abs_mean * 255.0 if dp20_abs_mean is not None else None,
            }
            t_info = per_tier[tier_name]
            lpips_txt = f"{t_info['lpips_mean']:.4f}" if t_info["lpips_mean"] is not None else "disabled"
            d02_txt = (
                f"{t_info['dark_lt02_dy_255_mean']:+.1f}/255"
                if t_info["dark_lt02_dy_255_mean"] is not None
                else "N/A"
            )
            print(
                f"[{tag} | {tier_name}] PSNR={t_info['psnr_rgb_mean']:.4f}, "
                f"SSIM={t_info['ssim_rgb_mean']:.4f}, LPIPS={lpips_txt}, dark<0.2 dY={d02_txt}",
                flush=True,
            )

    macro: dict[str, float | None] = {}
    for key in _METRIC_KEYS:
        vals = [per_tier[t][key] for t in VAL_TIERS]
        if all(v is not None for v in vals):
            macro[key] = float(statistics.fmean(float(v) for v in vals))
        else:
            macro[key] = None

    return {"per_tier": per_tier, "macro_mean": macro}


def evaluate_val256_modes(
    benchmarks_root: Path,
    *,
    checkpoint_path: Path,
    track_a_checkpoint: Path | None = None,
    recal_checkpoint_output: Path | None = None,
    source_root: Path | None = None,
    manifest: Path = Path("data/manifest.csv"),
    sources: Path = Path("data/sources.json"),
    recal_samples: int = 1000,
    recal_batch_size: int = 4,
    device: str = "auto",
    enable_lpips: bool = False,
    workers: int = 2,
    expected_count: int = 256,
    skip_val_eval: bool = False,
    output_path: Path | None = None,
    model_factory: Callable[..., nn.Module] | None = None,
) -> dict[str, Any]:
    """Run local HiFaceGAN BatchNorm diagnostics and optional Train-BN recalibration."""
    if skip_val_eval and recal_checkpoint_output is None:
        raise ValueError("--skip-val-eval requires --run-recal / recal_checkpoint_output")

    resolved_device = _resolve_device(device)
    ckpt_path = Path(checkpoint_path)
    sha_before = _sha256_file(ckpt_path)

    model, ckpt_25k, pre_state = _load_model_from_checkpoint(
        ckpt_path, device=resolved_device, model_factory=model_factory
    )

    recal_meta: dict[str, Any] | None = None
    recal_sha: str | None = None
    val256_results: dict[str, Any] = {}
    deltas: dict[str, Any] = {}

    lpips_metric = (
        make_lpips_metric(net="alex", version="0.1", device=resolved_device)
        if (not skip_val_eval and enable_lpips)
        else None
    )

    if not skip_val_eval:
        val256_results["bicubic"] = _evaluate_val256(
            benchmarks_root,
            model=None,
            device=resolved_device,
            lpips_metric=lpips_metric,
            use_per_image_bn=False,
            tag="bicubic",
            workers=workers,
            expected_count=expected_count,
        )

        if track_a_checkpoint is not None:
            model_10k, _, pre_10k = _load_model_from_checkpoint(
                Path(track_a_checkpoint), device=resolved_device, model_factory=model_factory
            )
            val256_results["hifacegan_10k_saved_bn"] = _evaluate_val256(
                benchmarks_root,
                model=model_10k,
                device=resolved_device,
                lpips_metric=lpips_metric,
                use_per_image_bn=False,
                tag="hifacegan_10k_saved_bn",
                workers=workers,
                expected_count=expected_count,
            )
            for key, tensor in model_10k.state_dict().items():
                if not torch.equal(pre_10k[key], tensor.detach().cpu()):
                    raise AssertionError(f"Track A 10k state mutated at {key}")
            del model_10k

        mode_a_res = _evaluate_val256(
            benchmarks_root,
            model=model,
            device=resolved_device,
            lpips_metric=lpips_metric,
            use_per_image_bn=False,
            tag="hifacegan_25k_saved_bn",
            workers=workers,
            expected_count=expected_count,
        )
        for key, tensor in model.state_dict().items():
            if not torch.equal(pre_state[key], tensor.detach().cpu()):
                raise AssertionError(f"Saved BN state mutated at {key}")
        val256_results["hifacegan_25k_saved_bn"] = mode_a_res

        mode_b_res = _evaluate_val256(
            benchmarks_root,
            model=model,
            device=resolved_device,
            lpips_metric=lpips_metric,
            use_per_image_bn=True,
            tag="hifacegan_25k_per_image_bn",
            workers=workers,
            expected_count=expected_count,
        )
        for key, tensor in model.state_dict().items():
            if not torch.equal(pre_state[key], tensor.detach().cpu()):
                raise AssertionError(f"Per-image BN mutated state at {key}")
        val256_results["hifacegan_25k_per_image_bn"] = mode_b_res

        def _delta(b_val: float | None, a_val: float | None) -> float | None:
            if b_val is None or a_val is None:
                return None
            return float(b_val) - float(a_val)

        deltas = {
            "per_tier": {
                tier: {
                    key: _delta(mode_b_res["per_tier"][tier][key], mode_a_res["per_tier"][tier][key])
                    for key in _DELTA_KEYS
                }
                for tier in VAL_TIERS
            },
            "macro_mean": {
                key: _delta(mode_b_res["macro_mean"][key], mode_a_res["macro_mean"][key])
                for key in _DELTA_KEYS
            },
        }

    if recal_checkpoint_output is not None:
        if source_root is None:
            raise ValueError("--source-root is required when running Train-BN recalibration")
        train_ds = TrackBSourcePairs(
            manifest=Path(manifest),
            sources=Path(sources),
            image_root=Path(source_root),
            split="train",
            base_seed=202611,
            epoch=0,
        )
        perm = epoch_permutation(len(train_ds), epoch=0, perm_seed_base=2026)
        n_samples = min(int(recal_samples), len(perm))
        recal_subset = Subset(train_ds, perm[:n_samples])
        recal_loader = DataLoader(
            recal_subset,
            batch_size=int(recal_batch_size),
            shuffle=False,
            num_workers=workers,
            pin_memory=(resolved_device.type == "cuda"),
        )
        recal_result = recalibrate_hifacegan_bn(model, recal_loader, resolved_device)
        post_state = recal_result.pop("post_state")

        recal_meta = {
            "source_checkpoint": str(ckpt_path),
            "source_checkpoint_sha256": sha_before,
            "split": "train",
            "num_samples": n_samples,
            "batch_size": int(recal_batch_size),
            "base_seed": 202611,
            "perm_seed_base": 2026,
            "epoch": 0,
            "averaging": "cumulative_moving_average (1 / (batch_idx + 1))",
            **recal_result,
        }
        recal_payload = dict(ckpt_25k)
        recal_payload["model_state"] = post_state
        recal_payload["bn_recalibration"] = recal_meta
        out_ckpt = Path(recal_checkpoint_output)
        out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(recal_payload, out_ckpt)
        recal_sha = _sha256_file(out_ckpt)

        if not skip_val_eval:
            val256_results["hifacegan_25k_bn_recal"] = _evaluate_val256(
                benchmarks_root,
                model=model,
                device=resolved_device,
                lpips_metric=lpips_metric,
                use_per_image_bn=False,
                tag="hifacegan_25k_bn_recal",
                workers=workers,
                expected_count=expected_count,
            )

    sha_after = _sha256_file(ckpt_path)
    if sha_after != sha_before:
        raise AssertionError(f"Source checkpoint SHA changed during run: {sha_after}")

    report: dict[str, Any] = {
        "phase": "HiFaceGAN_BN_Diagnostic_Local",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(resolved_device) if resolved_device.type == "cuda" else "CPU",
        "checkpoint": {
            "path": str(ckpt_path),
            "sha256": sha_before,
            "adaptation_step": ckpt_25k.get("adaptation_step"),
        },
        "bn_recalibration": recal_meta,
        "recal_checkpoint_path": str(recal_checkpoint_output) if recal_checkpoint_output else None,
        "recal_checkpoint_sha256": recal_sha,
        "val256_results": val256_results,
        "delta_per_image_bn_minus_saved_bn": deltas,
    }

    if output_path is not None:
        out_json = Path(output_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/checkpoints/track_b/hifacegan_best.pt"),
        help="Path to the HiFaceGAN Track B 25k checkpoint.",
    )
    parser.add_argument(
        "--track-a-checkpoint",
        type=Path,
        default=None,
        help="Optional HiFaceGAN Track A 10k checkpoint for Table 4.3 baseline row.",
    )
    parser.add_argument(
        "--benchmarks-root",
        type=Path,
        default=Path("data/track_b_b1_benchmarks"),
        help="Directory containing val256_mild, val256_medium, val256_severe.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write the JSON diagnostic report.",
    )
    parser.add_argument(
        "--run-recal",
        action="store_true",
        help="Also recompute Train-BN recalibrated running stats and save --recal-output.",
    )
    parser.add_argument(
        "--skip-val-eval",
        action="store_true",
        help="Skip val256 evaluation (use with --run-recal to only generate recal checkpoint).",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("data/CelebAMask-HQ/CelebA-HQ-img"),
        help="CelebAMask-HQ image folder (used when --run-recal is enabled).",
    )
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    parser.add_argument(
        "--recal-output",
        type=Path,
        default=Path("runs/checkpoints/track_b/hifacegan_25k_bn_recal.pt"),
        help="Output checkpoint path when --run-recal is enabled.",
    )
    parser.add_argument("--recal-samples", type=int, default=1000)
    parser.add_argument("--recal-batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--lpips", action="store_true", help="Also compute AlexNet v0.1 LPIPS.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--expected-count", type=int, default=256)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = evaluate_val256_modes(
        benchmarks_root=args.benchmarks_root,
        checkpoint_path=args.checkpoint,
        track_a_checkpoint=args.track_a_checkpoint,
        recal_checkpoint_output=args.recal_output if args.run_recal else None,
        source_root=args.source_root if args.run_recal else None,
        manifest=args.manifest,
        sources=args.sources,
        recal_samples=args.recal_samples,
        recal_batch_size=args.recal_batch_size,
        device=args.device,
        enable_lpips=args.lpips,
        workers=args.workers,
        expected_count=args.expected_count,
        skip_val_eval=args.skip_val_eval,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "recal_checkpoint_path": report["recal_checkpoint_path"],
                "recal_checkpoint_sha256": report["recal_checkpoint_sha256"],
                "val256_macro": {
                    k: v["macro_mean"] for k, v in report["val256_results"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
