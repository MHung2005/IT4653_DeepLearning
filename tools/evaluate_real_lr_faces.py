"""Visual evaluation of Real-World LR Faces across checkpoints.

Protocol:
  - Native 64x64 pixel real-world crops (from historical/public domain street photos).
  - Strictly requires exact 64x64 resolution; auto-resizing is forbidden.
  - No synthetic degradation before inference.
  - Strictly visual evaluation: NO HR reference exists, NO fake PSNR/SSIM.
  - Compares: LR Native (Nearest 256), Bicubic (256), E3 (30k EMA), Fine-tune 1k EMA, Fine-tune 5k EMA (checkpoint_step_5000.pt), plus optional notable intermediate checkpoints.
  - Strict metadata verification: enforces step matching and EMA availability.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from face_sr.config import load_config
from face_sr.data.degrade import bicubic_upsample
from face_sr.models.registry import build_model


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_model_ema(
    checkpoint_path: Path,
    config_path: Path,
    device: torch.device,
    expected_step: Optional[int] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load model EMA weights strictly; fail if missing or step mismatches."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Required checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "ema_state_dict" not in ckpt:
        raise KeyError(
            f"Checkpoint {checkpoint_path} has no 'ema_state_dict'! "
            "EMA weights are strictly required."
        )

    actual_step = ckpt.get("step")
    if expected_step is not None and actual_step != expected_step:
        raise ValueError(
            f"Checkpoint {checkpoint_path} step mismatch! "
            f"Expected step {expected_step}, but found {actual_step}."
        )

    cfg = load_config(config_path)
    model = build_model(cfg["model"]).to(device)
    model.eval()
    model.load_state_dict(ckpt["ema_state_dict"], strict=True)

    meta = {
        "step": actual_step,
        "best_val_psnr": ckpt.get("best_val_psnr"),
        "sha256": compute_file_sha256(checkpoint_path),
        "path": str(checkpoint_path),
    }
    return model, meta


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def render_strip(panels: List[Tuple[str, Image.Image, Optional[str]]]) -> Image.Image:
    """Render horizontal strip of panels."""
    panel_w, panel_h = panels[0][1].size
    header_h = 36
    footer_h = 36
    total_h = panel_h + header_h + footer_h
    total_w = panel_w * len(panels)

    canvas = Image.new("RGB", (total_w, total_h), color=(24, 28, 36))
    draw = ImageDraw.Draw(canvas)

    for i, (title, img, sub) in enumerate(panels):
        x = i * panel_w
        canvas.paste(img, (x, header_h))
        draw.text((x + 8, 8), title, fill=(240, 240, 240))
        if sub:
            draw.text((x + 8, header_h + panel_h + 8), sub, fill=(160, 200, 240))

    return canvas


def evaluate_real_faces(
    image_paths: List[Path],
    models: List[Tuple[str, torch.nn.Module, Dict[str, Any]]],
    output_dir: Path,
    device: torch.device,
    provenance_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    # Map provenance items by id if provided
    prov_items = {}
    if provenance_info and "items" in provenance_info:
        for it in provenance_info["items"]:
            prov_items[it["id"]] = it

    for img_path in image_paths:
        img_id = img_path.stem.replace("_native64", "")
        raw_img = Image.open(img_path).convert("RGB")
        w, h = raw_img.size

        # Enforce exact 64x64 native crop
        if (w, h) != (64, 64):
            raise ValueError(
                f"Image {img_path} has resolution {w}x{h}, but exact native 64x64 is required. "
                "Automatic resizing is forbidden for native real-world LR evaluation."
            )

        lr_tensor = TF.to_tensor(raw_img).unsqueeze(0).to(device)

        # 1. Nearest neighbor preview (256x256)
        lr_nn = TF.resize(lr_tensor.squeeze(0), [256, 256], interpolation=InterpolationMode.NEAREST)
        lr_nn_pil = tensor_to_pil(lr_nn)

        # 2. Bicubic upsample (256x256)
        bic_tensor = bicubic_upsample(lr_tensor, hr_size=256).squeeze(0)
        bic_pil = tensor_to_pil(bic_tensor)

        panels = [
            ("LR (Native 64x64)", lr_nn_pil, f"Source: {img_path.name}"),
            ("Bicubic (x4)", bic_pil, "Baseline"),
        ]

        sample_provenance = prov_items.get(img_id, {})
        sample_meta = {
            "image_id": img_id,
            "source_path": str(img_path),
            "input_resolution": "64x64",
            "file_sha256": compute_file_sha256(img_path),
            "source_provenance": sample_provenance,
            "outputs": {},
        }

        # Model inferences
        with torch.inference_mode():
            for name, model, meta in models:
                sr_tensor = model(lr_tensor).squeeze(0).clamp(0.0, 1.0)
                sr_pil = tensor_to_pil(sr_tensor)

                # Save individual image
                safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
                indiv_path = output_dir / f"{img_id}_{safe_name}.png"
                sr_pil.save(indiv_path)

                subtitle = f"Step {meta['step']}"
                panels.append((name, sr_pil, subtitle))
                sample_meta["outputs"][name] = str(indiv_path)

        # Render and save strip
        strip = render_strip(panels)
        strip_path = output_dir / f"{img_id}_comparison_strip.png"
        strip.save(strip_path)
        sample_meta["strip_path"] = str(strip_path)
        results.append(sample_meta)
        print(f"  [Real LR] Processed {img_id} -> {strip_path}")

    # Write provenance and summary
    summary = {
        "title": "Real-World Photograph LR Evaluation",
        "protocol": "Real native 64x64 LR crops, strictly visual, no HR reference, no fake PSNR/SSIM",
        "models": [
            {
                "name": name,
                "step": meta["step"],
                "checkpoint_path": meta["path"],
                "checkpoint_sha256": meta["sha256"],
            }
            for name, _, meta in models
        ],
        "samples": results,
    }
    summary_path = output_dir / "real_lr_evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"  [Real LR] Summary report saved to {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate real LR faces across checkpoints.")
    parser.add_argument("--e3-ckpt", type=str, default="runs/phase_e3_30k/best.pt")
    parser.add_argument("--pilot-ckpt", type=str, default="runs/phase_e4_pilot_1k/last.pt")
    parser.add_argument("--finetune-5k-ckpt", type=str, default="runs/phase_e4_finetune_5k/checkpoint_step_5000.pt")
    parser.add_argument("--extra-ckpts", nargs="*", default=[], help="Optional extra checkpoints in name:path:step format")
    parser.add_argument("--config", type=str, default="configs/face_swinir_sparnethd_finetune.yaml")
    parser.add_argument("--output-dir", type=str, default="runs/phase_e4_finetune_5k/real_eval")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    # 1. Strictly load required models with metadata & step verification
    models_to_run = []

    # E3 (Step 30000)
    e3_path = Path(args.e3_ckpt)
    m_e3, meta_e3 = load_model_ema(e3_path, Path("configs/face_swinir.yaml"), device, expected_step=30000)
    models_to_run.append(("E3 (30k EMA)", m_e3, meta_e3))

    # Pilot 1k (Step 1000)
    pilot_path = Path(args.pilot_ckpt)
    m_1k, meta_1k = load_model_ema(pilot_path, Path(args.config), device, expected_step=1000)
    models_to_run.append(("Fine-tune 1k EMA", m_1k, meta_1k))

    # Optional extra checkpoints (e.g. intermediate milestone)
    for extra in args.extra_ckpts:
        parts = extra.split(":")
        if len(parts) == 3:
            name, path_str, exp_step_str = parts
            exp_step = int(exp_step_str)
        elif len(parts) == 2:
            name, path_str = parts
            exp_step = None
        else:
            raise ValueError(f"Invalid extra checkpoint format '{extra}'. Use name:path[:step]")
        m_extra, meta_extra = load_model_ema(Path(path_str), Path(args.config), device, expected_step=exp_step)
        models_to_run.append((name, m_extra, meta_extra))

    # Fine-tune 5k (Strictly Step 5000 from checkpoint_step_5000.pt)
    finetune_5k_path = Path(args.finetune_5k_ckpt)
    m_5k, meta_5k = load_model_ema(finetune_5k_path, Path(args.config), device, expected_step=5000)
    models_to_run.append(("Fine-tune 5k EMA", m_5k, meta_5k))

    # Real LR image crops
    real_images = [
        Path("runs/real_lr_demo/street_background_native64.png"),
        Path("runs/real_lr_demo/street_right_native64.png"),
        Path("runs/real_lr_demo/crowd_hat_native64.png"),
    ]
    for p in real_images:
        if not p.is_file():
            raise FileNotFoundError(f"Real LR sample not found: {p}")

    # Load provenance info if available
    prov_path = Path("runs/real_lr_demo/provenance.json")
    prov_info = json.loads(prov_path.read_text()) if prov_path.is_file() else None

    evaluate_real_faces(
        image_paths=real_images,
        models=models_to_run,
        output_dir=Path(args.output_dir),
        device=device,
        provenance_info=prov_info,
    )


if __name__ == "__main__":
    main()
