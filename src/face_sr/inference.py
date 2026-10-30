"""Inference CLI for Face Super-Resolution."""

import argparse
from pathlib import Path
from typing import Optional, Tuple
from PIL import Image, ImageOps
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from face_sr.config import load_config
from face_sr.data.degrade import bicubic_upsample, track_a_degrade
from face_sr.metrics import calculate_psnr
from face_sr.models.registry import build_model
from face_sr.train import load_checkpoint


def load_input_image(image_path: str | Path, target_hr_size: int = 256, target_lr_size: int = 64) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Load an input image and determine whether it is HR or LR.

    If HR: derives LR using the shared bicubic antialias degradation.
    If LR: returns LR directly and HR=None.

    Returns:
        lr_tensor: [3, 64, 64] in [0, 1]
        hr_tensor: [3, 256, 256] in [0, 1] or None
    """
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        tensor = TF.to_tensor(img).float()

    h, w = tensor.shape[-2:]
    if h == target_lr_size and w == target_lr_size:
        # Input is already LR 64x64
        return tensor.clamp(0.0, 1.0), None

    # Input is treated as HR (resizing to 256x256 if necessary)
    if (h, w) != (target_hr_size, target_hr_size):
        hr_tensor = TF.resize(
            tensor,
            [target_hr_size, target_hr_size],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ).clamp(0.0, 1.0)
    else:
        hr_tensor = tensor.clamp(0.0, 1.0)

    # Derive LR deterministically using shared Track A function
    lr_tensor = track_a_degrade(hr_tensor, lr_size=target_lr_size)
    return lr_tensor, hr_tensor


def select_checkpoint_weights(
    checkpoint: dict,
    weights_mode: str = "auto",
) -> Tuple[dict, str]:
    """Select appropriate model weights from checkpoint according to requested mode.

    Modes:
      - 'auto': use 'ema_state_dict' if present, otherwise fall back to 'model_state_dict'.
      - 'ema': strictly require 'ema_state_dict', fail if not present.
      - 'raw': strictly load 'model_state_dict' (online model).
    """
    mode = weights_mode.lower()
    if mode not in ("auto", "ema", "raw"):
        raise ValueError(f"Invalid weights mode: '{weights_mode}'. Must be one of ['auto', 'ema', 'raw'].")

    has_ema = "ema_state_dict" in checkpoint and checkpoint["ema_state_dict"] is not None

    if mode == "ema":
        if not has_ema:
            raise ValueError("Requested --weights ema, but checkpoint does not contain 'ema_state_dict'.")
        return checkpoint["ema_state_dict"], "ema"
    elif mode == "raw":
        if "model_state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain 'model_state_dict'.")
        return checkpoint["model_state_dict"], "raw"
    else:  # auto
        if has_ema:
            return checkpoint["ema_state_dict"], "ema"
        if "model_state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain 'model_state_dict'.")
        return checkpoint["model_state_dict"], "raw"


def run_inference(
    checkpoint_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    attention_checkpoint_path: Optional[str | Path] = None,
    device: Optional[torch.device] = None,
    weights_mode: str = "auto",
) -> Path:
    """Run model inference on single image and save visual comparison.

    Supports single model inference (4 panels with HR or 3 without) or
    dual-checkpoint comparison (5 panels with HR or 4 without) when attention_checkpoint_path is provided.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Load input
    lr_tensor, hr_tensor = load_input_image(input_path)

    # Load baseline/primary checkpoint and model
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config") or load_config("configs/residual_small.yaml")
    model = build_model(config).to(device)

    weights_dict, selected_type = select_checkpoint_weights(checkpoint, weights_mode)
    print(f"[INFO] Primary model weights loaded: '{selected_type}' (mode: {weights_mode})")
    model.load_state_dict(weights_dict)
    model.eval()

    # Forward pass: model receives ONLY lr_batch
    lr_batch = lr_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        sr_batch = model(lr_batch)
    sr_tensor = sr_batch.squeeze(0).clamp(0.0, 1.0).cpu()

    # Optional second (attention) checkpoint
    attn_sr_tensor = None
    if attention_checkpoint_path is not None:
        attn_ckpt_path = Path(attention_checkpoint_path)
        if not attn_ckpt_path.is_file():
            raise FileNotFoundError(f"Attention checkpoint not found: {attn_ckpt_path}")
        attn_ckpt = torch.load(attn_ckpt_path, map_location="cpu", weights_only=False)
        attn_cfg = attn_ckpt.get("config") or load_config("configs/face_attn_sr.yaml")
        attn_model = build_model(attn_cfg).to(device)
        attn_weights_dict, attn_type = select_checkpoint_weights(attn_ckpt, weights_mode)
        print(f"[INFO] Attention model weights loaded: '{attn_type}' (mode: {weights_mode})")
        attn_model.load_state_dict(attn_weights_dict)
        attn_model.eval()
        with torch.no_grad():
            attn_sr_batch = attn_model(lr_batch)
        attn_sr_tensor = attn_sr_batch.squeeze(0).clamp(0.0, 1.0).cpu()

    # Bicubic baseline
    bicubic_sr = bicubic_upsample(lr_tensor.unsqueeze(0), hr_size=256).squeeze(0).clamp(0.0, 1.0).cpu()

    # LR displayed at 256x256 via nearest-neighbor to visualize pixelation
    lr_disp = TF.resize(
        lr_tensor,
        [256, 256],
        interpolation=InterpolationMode.NEAREST,
    ).clamp(0.0, 1.0).cpu()

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if hr_tensor is not None:
        # Compute PSNRs
        bicubic_psnr, _ = calculate_psnr(bicubic_sr, hr_tensor, crop_border=4)
        cnn_psnr, _ = calculate_psnr(sr_tensor, hr_tensor, crop_border=4)
        print("Metrics vs HR (RGB, crop=4, data_range=1.0):")
        print(f"  Bicubic PSNR : {bicubic_psnr:.2f} dB")
        print(f"  CNN Model    : {cnn_psnr:.2f} dB")
        if attn_sr_tensor is not None:
            attn_psnr, _ = calculate_psnr(attn_sr_tensor, hr_tensor, crop_border=4)
            print(f"  Attention CNN: {attn_psnr:.2f} dB")
            panels = [lr_disp, bicubic_sr, sr_tensor, attn_sr_tensor, hr_tensor]
        else:
            panels = [lr_disp, bicubic_sr, sr_tensor, hr_tensor]
    else:
        if attn_sr_tensor is not None:
            panels = [lr_disp, bicubic_sr, sr_tensor, attn_sr_tensor]
        else:
            panels = [lr_disp, bicubic_sr, sr_tensor]

    comparison = torch.cat(panels, dim=-1)
    pil_img = TF.to_pil_image(comparison)
    pil_img.save(out_file)
    print(f"Saved inference comparison to: {out_file}")
    return out_file


def main():
    parser = argparse.ArgumentParser(description="Run Face SR model inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint (.pt)")
    parser.add_argument(
        "--attention-checkpoint",
        type=str,
        default=None,
        help="Optional path to attention checkpoint for comparative 5-panel inference",
    )
    parser.add_argument("--input", type=str, required=True, help="Path to input HR or LR image")
    parser.add_argument("--output", type=str, default="runs/inference/comparison.png", help="Path to output image")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cuda' or 'cpu')")
    parser.add_argument(
        "--weights",
        type=str,
        default="auto",
        choices=["auto", "ema", "raw"],
        help="Checkpoint weights mode: 'auto' (EMA if available, else raw), 'ema', or 'raw' (default: auto)",
    )
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else None
    run_inference(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        output_path=args.output,
        attention_checkpoint_path=args.attention_checkpoint,
        device=device,
        weights_mode=args.weights,
    )


if __name__ == "__main__":
    main()

