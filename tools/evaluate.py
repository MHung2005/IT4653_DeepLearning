"""Evaluate frozen 128→512 face pairs with RGB PSNR, SSIM, and optional LPIPS."""

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from face_sr.metrics import make_lpips_metric, psnr_rgb, ssim_rgb
from face_sr.pairs import FacePairs
from face_sr.sparnet import make_sparnet
from face_sr.hifacegan import make_hifacegan
from face_sr.psfrgan import PSFRGANX4, make_psfr_generator, make_psfr_parse


def bicubic(lr: torch.Tensor) -> torch.Tensor:
    array = ((lr + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
    image = Image.fromarray(array, mode="RGB").resize((512, 512), Image.Resampling.BICUBIC)
    return torch.from_numpy(np.asarray(image).copy().transpose(2, 0, 1)).float() / 127.5 - 1


def _load_sample_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    ids = payload["ids"] if isinstance(payload, dict) else payload
    return set(ids)


def _load_model(method: str, checkpoint: Path | None, upstream: Path | None,
                device: torch.device) -> torch.nn.Module | None:
    if method == "bicubic":
        return None
    if checkpoint is None:
        raise ValueError("--checkpoint is required for a trained model")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    expected_models = {
        "sparnet": "SPARNet-x4-L1",
        "hifacegan": "HiFaceGAN-x4-L1",
        "psfrgan": "PSFRGAN-x4-L1",
    }
    expected = expected_models[method]
    if ckpt["identity"]["model"] != expected:
        raise ValueError(f"Checkpoint is not {expected}")
    default_upstreams = {
        "sparnet": Path("external/Face-SPARNet"),
        "hifacegan": Path("external/Face-Renovation"),
        "psfrgan": Path("external/PSFRGAN"),
    }
    resolved_upstream = upstream or default_upstreams[method]
    model_args = ckpt["identity"]["model_args"]
    if method == "sparnet":
        model = make_sparnet(resolved_upstream, **model_args)
    elif method == "hifacegan":
        model = make_hifacegan(resolved_upstream, **model_args)
    else:
        model = PSFRGANX4(
            make_psfr_parse(resolved_upstream),
            make_psfr_generator(resolved_upstream, **model_args),
        )
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval()


def evaluate(args: argparse.Namespace) -> dict:
    dataset = FacePairs(args.pairs, args.split)
    if args.max_samples:
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(args.method, args.checkpoint, args.upstream, device)

    model_peak_vram_gb = None
    if model is not None and len(dataset) > 0:
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            _ = model(dataset[0]["lr"][None].to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()
            model_peak_vram_gb = torch.cuda.max_memory_allocated() / 2**30

    lpips_metric = None
    if getattr(args, "lpips", False):
        lpips_metric = make_lpips_metric(
            net=getattr(args, "lpips_net", "alex"),
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    target_sample_ids = _load_sample_ids(getattr(args, "sample_ids", None))
    saved_sample_ids: set[str] = set()
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers)
    rows = []
    infer_ms_list = []

    with torch.inference_mode():
        for sample in loader:
            sample_id = sample["id"][0]
            lr, hr = sample["lr"][0], sample["hr"][0]
            if model is not None and device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if model is None:
                pred_raw = bicubic(lr)
                pred_device = None
            else:
                pred_device = model(lr[None].to(device))[0]
                if device.type == "cuda":
                    torch.cuda.synchronize()
                pred_raw = pred_device.cpu()
            infer_ms_list.append((time.perf_counter() - t0) * 1000.0)

            if pred_raw.shape != hr.shape:
                raise ValueError(f"Output shape {pred_raw.shape} != HR {hr.shape}")
            if not torch.isfinite(pred_raw).all():
                raise FloatingPointError(f"Non-finite prediction for {sample_id}")
            pred = ((pred_raw + 1) / 2).clamp(0, 1)
            hr_01 = ((hr + 1) / 2).clamp(0, 1)
            psnr_val = psnr_rgb(pred, hr_01)
            ssim_val = ssim_rgb(pred, hr_01)
            if math.isnan(psnr_val) or math.isnan(ssim_val):
                raise FloatingPointError(f"NaN metric for {sample_id}")

            row: dict[str, str | float] = {
                "id": sample_id,
                "psnr_rgb": psnr_val,
                "ssim_rgb": ssim_val,
            }
            if lpips_metric is not None:
                pred_for_lpips = (
                    pred if pred_device is None
                    else ((pred_device + 1) / 2).clamp(0, 1)
                )
                lpips_val = lpips_metric.score(pred_for_lpips, hr_01)
                if not math.isfinite(lpips_val):
                    raise FloatingPointError(f"Non-finite LPIPS for {sample_id}")
                row["lpips"] = lpips_val
            rows.append(row)

            should_save = bool(args.samples_dir) and (
                sample_id in target_sample_ids
                if target_sample_ids is not None
                else len(rows) <= args.save_samples
            )
            if should_save:
                args.samples_dir.mkdir(parents=True, exist_ok=True)
                image = (pred.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                Image.fromarray(image).save(
                    args.samples_dir / f"{sample_id.replace(':', '__')}.png"
                )
                saved_sample_ids.add(sample_id)

    if args.samples_dir and target_sample_ids is not None and not args.max_samples:
        missing = target_sample_ids - saved_sample_ids
        if missing:
            raise ValueError(f"Requested sample IDs missing from {args.split}: {sorted(missing)}")

    eval_peak_vram_gb = (
        torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    )
    summary: dict = {
        "method": args.method,
        "split": args.split,
        "count": len(rows),
        "psnr_rgb_mean": statistics.mean(float(row["psnr_rgb"]) for row in rows),
        "ssim_rgb_mean": statistics.mean(float(row["ssim_rgb"]) for row in rows),
        "crop_border": 4,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "inference_ms_mean": statistics.mean(infer_ms_list),
        "inference_ms_median": statistics.median(infer_ms_list),
        "total_inference_seconds": sum(infer_ms_list) / 1000.0,
        "peak_vram_gb": None if model_peak_vram_gb is None else round(model_peak_vram_gb, 4),
        "eval_peak_vram_gb": None if eval_peak_vram_gb is None else round(eval_peak_vram_gb, 4),
    }
    if lpips_metric is not None:
        summary["lpips_mean"] = statistics.mean(float(row["lpips"]) for row in rows)
        summary["lpips_config"] = lpips_metric.config

    fieldnames = ("id", "psnr_rgb", "ssim_rgb", "lpips") if lpips_metric is not None else (
        "id", "psnr_rgb", "ssim_rgb"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--method", choices=("bicubic", "sparnet", "hifacegan", "psfrgan"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--samples-dir", type=Path)
    parser.add_argument("--save-samples", type=int, default=8)
    parser.add_argument("--sample-ids", type=Path)
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--lpips-net", choices=("alex", "vgg", "squeeze"), default="alex")
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
