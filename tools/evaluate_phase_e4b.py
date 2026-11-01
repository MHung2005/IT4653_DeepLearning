"""One-pass final test comparison for the frozen Phase E3 FaceSwinIR EMA model."""

import csv
import hashlib
import json
from pathlib import Path
import time

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from face_sr.data.dataset import FaceSRDataset
from face_sr.data.degrade import bicubic_upsample
from face_sr.eval.bootstrap import compute_paired_bootstrap_ci
from face_sr.inference import select_checkpoint_weights
from face_sr.metrics import calculate_psnr, calculate_ssim
from face_sr.models.registry import build_model, count_trainable_parameters
from tools.evaluate_milestone_d import validate_evaluation_preconditions


FROZEN_E3_SHA256 = "40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323"
EXPECTED_TEST_IMAGES = 2824
METRIC_NAMES = ("bicubic", "baseline", "attention", "swinir_ema")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_visual_ids(image_ids: list[str], manifest_checksum: str, seed: int = 42) -> list[str]:
    """Select examples before inference without ranking by model performance."""
    unique_ids = set(image_ids)
    if len(unique_ids) != len(image_ids):
        raise ValueError("Test split contains duplicate image IDs")
    return sorted(
        unique_ids,
        key=lambda image_id: hashlib.sha256(
            f"{manifest_checksum}|{seed}|{image_id}".encode("utf-8")
        ).digest(),
    )[:6]


def validate_frozen_swinir(checkpoint: dict, sha256: str, manifest_checksum: str) -> dict:
    """Reject a different model or weights before opening test images."""
    if sha256 != FROZEN_E3_SHA256:
        raise ValueError(f"FaceSwinIR checkpoint SHA-256 changed: {sha256}")
    if checkpoint.get("step") != 30000:
        raise ValueError(f"FaceSwinIR checkpoint step must be 30000: {checkpoint.get('step')}")
    if checkpoint.get("config", {}).get("model", {}).get("name") != "face_swinir":
        raise ValueError("Expected a face_swinir checkpoint")
    if checkpoint.get("manifest_checksum") != manifest_checksum:
        raise ValueError("FaceSwinIR checkpoint manifest checksum mismatch")
    weights, source = select_checkpoint_weights(checkpoint, weights_mode="ema")
    if source != "ema":
        raise ValueError("Final evaluation requires EMA weights")
    return weights


def make_visual(sample: dict, image_id: str) -> Image.Image:
    labels = ("LR nearest", "Bicubic", "ResidualSmall", "FaceAttnSR", "FaceSwinIR EMA", "Target HR")
    model_keys = (None, "bicubic", "baseline", "attention", "swinir_ema", None)
    lr_preview = TF.resize(sample["lr"], [256, 256], interpolation=InterpolationMode.NEAREST)
    tensors = (lr_preview, sample["bicubic"], sample["baseline"], sample["attention"], sample["swinir_ema"], sample["hr"])
    canvas = Image.new("RGB", (1536, 292), (28, 28, 28))
    draw = ImageDraw.Draw(canvas)
    for col, (label, tensor, model_key) in enumerate(zip(labels, tensors, model_keys)):
        caption = label if model_key is None else f"{label} {sample[model_key + '_psnr']:.2f} dB"
        draw.text((col * 256 + 8, 10), caption, fill=(240, 240, 240))
        canvas.paste(TF.to_pil_image(tensor), (col * 256, 36))
    draw.text((1320, 10), f"ID {image_id}", fill=(240, 240, 240))
    return canvas


def run_final_test(
    baseline_checkpoint: str | Path,
    attention_checkpoint: str | Path,
    swinir_checkpoint: str | Path,
    manifest_path: str | Path,
    images_root: str | Path,
    output_dir: str | Path,
    device: torch.device,
    batch_size: int = 16,
) -> dict:
    paths = [Path(baseline_checkpoint), Path(attention_checkpoint), Path(swinir_checkpoint), Path(manifest_path), Path(images_root)]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    base_path, attn_path, swin_path, manifest, root = paths
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if (Path(output_dir) / "summary.json").exists():
        raise FileExistsError("Final test summary already exists; refusing to run test again")

    base_data = torch.load(base_path, map_location="cpu", weights_only=False)
    attn_data = torch.load(attn_path, map_location="cpu", weights_only=False)
    swin_data = torch.load(swin_path, map_location="cpu", weights_only=False)
    cnn_check = validate_evaluation_preconditions(
        base_data, attn_data, manifest, expected_test_images=EXPECTED_TEST_IMAGES
    )
    swin_hash = sha256_file(swin_path)
    ema_weights = validate_frozen_swinir(swin_data, swin_hash, cnn_check["manifest_checksum"])
    checkpoint_meta = {
        "baseline": {"sha256": sha256_file(base_path), "step": base_data["step"]},
        "attention": {"sha256": sha256_file(attn_path), "step": attn_data["step"]},
        "swinir_ema": {"sha256": swin_hash, "step": swin_data["step"], "weights": "ema"},
    }

    models = {}
    for name, checkpoint, state in (
        ("baseline", base_data, base_data["model_state_dict"]),
        ("attention", attn_data, attn_data["model_state_dict"]),
        ("swinir_ema", swin_data, ema_weights),
    ):
        model = build_model(checkpoint["config"]).to(device)
        model.load_state_dict(state, strict=True)
        model.eval()
        models[name] = model
        checkpoint_meta[name]["parameters"] = count_trainable_parameters(model)
    del base_data, attn_data, swin_data, ema_weights

    dataset = FaceSRDataset(images_root=root, manifest_path=manifest, split="test")
    if len(dataset) != EXPECTED_TEST_IMAGES:
        raise ValueError(f"Expected {EXPECTED_TEST_IMAGES} test images, got {len(dataset)}")
    selected_ids = choose_visual_ids(
        [row.image_id for row in dataset.samples], cnn_check["manifest_checksum"]
    )
    selected_set = set(selected_ids)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    records = []
    visual_samples = {}
    started = time.perf_counter()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, 1):
            lr = batch["lr"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)
            outputs = {
                "bicubic": bicubic_upsample(lr).clamp(0.0, 1.0),
                **{name: model(lr).clamp(0.0, 1.0) for name, model in models.items()},
            }
            metrics = {}
            for name in METRIC_NAMES:
                _, psnr = calculate_psnr(outputs[name], hr, crop_border=4)
                _, ssim = calculate_ssim(outputs[name], hr, crop_border=4)
                metrics[name] = (psnr, ssim)
            for index, image_id in enumerate(batch["image_id"]):
                row = {"image_id": image_id}
                for name in METRIC_NAMES:
                    row[f"{name}_psnr"] = metrics[name][0][index]
                    row[f"{name}_ssim"] = metrics[name][1][index]
                row["swinir_minus_baseline_psnr"] = row["swinir_ema_psnr"] - row["baseline_psnr"]
                row["swinir_minus_attention_psnr"] = row["swinir_ema_psnr"] - row["attention_psnr"]
                records.append(row)
                if image_id in selected_set:
                    visual_samples[image_id] = {
                        "lr": lr[index].cpu(), "hr": hr[index].cpu(),
                        **{name: output[index].cpu() for name, output in outputs.items()},
                        **{f"{name}_psnr": row[f"{name}_psnr"] for name in METRIC_NAMES},
                    }
            if batch_index % 50 == 0 or batch_index == len(loader):
                print(f"Processed {len(records)}/{len(dataset)} test images", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_seconds = round(time.perf_counter() - started, 2)
    if len(records) != EXPECTED_TEST_IMAGES or len({r["image_id"] for r in records}) != EXPECTED_TEST_IMAGES:
        raise RuntimeError("Incomplete or duplicate test records")
    if set(visual_samples) != selected_set:
        raise RuntimeError("Missing preselected visual samples")

    means = {
        name: {
            "psnr_db": sum(row[f"{name}_psnr"] for row in records) / len(records),
            "ssim": sum(row[f"{name}_ssim"] for row in records) / len(records),
        }
        for name in METRIC_NAMES
    }
    comparisons = {}
    for reference in ("baseline", "attention"):
        delta_psnr = [row[f"swinir_minus_{reference}_psnr"] for row in records]
        delta_ssim = [row["swinir_ema_ssim"] - row[f"{reference}_ssim"] for row in records]
        comparisons[f"swinir_ema_vs_{reference}"] = {
            "delta_psnr_db": sum(delta_psnr) / len(delta_psnr),
            "delta_ssim": sum(delta_ssim) / len(delta_ssim),
            "psnr_bootstrap": compute_paired_bootstrap_ci(delta_psnr),
            "ssim_bootstrap": compute_paired_bootstrap_ci(delta_ssim),
        }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "test_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    visuals_dir = output / "comparisons"
    visuals_dir.mkdir(exist_ok=True)
    panels = []
    for image_id in selected_ids:
        panel = make_visual(visual_samples[image_id], image_id)
        panel.save(visuals_dir / f"compare_id_{image_id}.png")
        panels.append(panel)
    grid = Image.new("RGB", (1536, 292 * len(panels)))
    for index, panel in enumerate(panels):
        grid.paste(panel, (0, index * 292))
    grid.save(output / "visual_comparison_grid.png")

    summary = {
        "phase": "E4b",
        "dataset": {
            "name": "CelebAMask-HQ", "split": "test", "num_images": len(records),
            "manifest_checksum": cnn_check["manifest_checksum"],
        },
        "protocol": {
            "color_space": "RGB", "crop_border": 4, "data_range": 1.0,
            "degradation": "Track A bicubic antialias 256x256 to 64x64",
            "checkpoint_selection": "validation only; FaceSwinIR EMA frozen before this test",
            "batch_size": batch_size,
        },
        "checkpoints": checkpoint_meta,
        "means": means,
        "comparisons": comparisons,
        "visual_selection": {
            "method": "SHA-256 rank of manifest checksum, seed 42, and test image ID",
            "selected_ids": selected_ids,
        },
        "inference_seconds": inference_seconds,
        "note": "FaceSwinIR has more parameters and compute than the CNNs; this is not a compute-matched ablation.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"means": means, "comparisons": comparisons, "inference_seconds": inference_seconds}, indent=2), flush=True)
    return summary
