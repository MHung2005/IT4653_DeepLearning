"""Evaluation and 5-panel comparison generator for Milestone B."""

from pathlib import Path
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from torch.utils.data import DataLoader

from face_sr.data.dataset import FaceSRDataset
from face_sr.data.degrade import bicubic_upsample
from face_sr.metrics import calculate_psnr
from face_sr.models.registry import build_model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}")

    # Paths
    images_root = Path("data/CelebAMask-HQ/CelebA-HQ-img")
    manifest_path = Path("data/splits_pilot/manifest.csv")
    baseline_ckpt_path = Path("runs/milestone_b_baseline/best.pt")
    attention_ckpt_path = Path("runs/milestone_b_attention/best.pt")
    out_comparison_path = Path("runs/milestone_b_comparison.png")

    assert manifest_path.is_file(), f"Manifest not found: {manifest_path}"
    assert baseline_ckpt_path.is_file(), f"Baseline ckpt not found: {baseline_ckpt_path}"
    assert attention_ckpt_path.is_file(), f"Attention ckpt not found: {attention_ckpt_path}"

    # Load validation split ONLY (strictly no test split)
    val_dataset = FaceSRDataset(
        images_root=images_root,
        manifest_path=manifest_path,
        split="val",
    )
    print(f"Validation dataset size: {len(val_dataset)} images (Split: val strictly)")
    assert len(val_dataset) == 64

    # Load Baseline Model
    baseline_data = torch.load(baseline_ckpt_path, map_location="cpu", weights_only=False)
    baseline_cfg = baseline_data.get("config", {"model": {"name": "residual_small", "attention": False}})
    baseline_model = build_model(baseline_cfg).to(device)
    baseline_model.load_state_dict(baseline_data["model_state_dict"])
    baseline_model.eval()

    # Load Attention Model
    attention_data = torch.load(attention_ckpt_path, map_location="cpu", weights_only=False)
    attention_cfg = attention_data.get("config", {"model": {"name": "face_attn_sr", "attention": True}})
    attention_model = build_model(attention_cfg).to(device)
    attention_model.load_state_dict(attention_data["model_state_dict"])
    attention_model.eval()

    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2)

    bicubic_psnrs = []
    baseline_psnrs = []
    attention_psnrs = []

    first_sample = None

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            lr = batch["lr"].to(device)
            hr = batch["hr"].to(device)

            # 1. Bicubic
            bicubic_sr = bicubic_upsample(lr, hr_size=256).clamp(0.0, 1.0)
            bic_p, _ = calculate_psnr(bicubic_sr, hr, crop_border=4)
            bicubic_psnrs.append(bic_p)

            # 2. Baseline Model
            base_sr = baseline_model(lr).clamp(0.0, 1.0)
            base_p, _ = calculate_psnr(base_sr, hr, crop_border=4)
            baseline_psnrs.append(base_p)

            # 3. Attention Model
            attn_sr = attention_model(lr).clamp(0.0, 1.0)
            attn_p, _ = calculate_psnr(attn_sr, hr, crop_border=4)
            attention_psnrs.append(attn_p)

            if i == 0:
                first_sample = {
                    "lr": lr.squeeze(0).cpu(),
                    "bicubic": bicubic_sr.squeeze(0).cpu(),
                    "baseline": base_sr.squeeze(0).cpu(),
                    "attention": attn_sr.squeeze(0).cpu(),
                    "hr": hr.squeeze(0).cpu(),
                    "image_id": batch.get("image_id", ["sample_0"])[0],
                    "bic_p": bic_p,
                    "base_p": base_p,
                    "attn_p": attn_p,
                }

    mean_bicubic = sum(bicubic_psnrs) / len(bicubic_psnrs)
    mean_baseline = sum(baseline_psnrs) / len(baseline_psnrs)
    mean_attention = sum(attention_psnrs) / len(attention_psnrs)

    print("\n" + "=" * 60)
    print("=== Validation Results on 64 Pilot IDs ===")
    print("=" * 60)
    print(f"Bicubic Baseline Mean PSNR : {mean_bicubic:.4f} dB")
    print(f"Baseline CNN Mean PSNR     : {mean_baseline:.4f} dB (Gain over Bicubic: +{mean_baseline - mean_bicubic:.4f} dB)")
    print(f"Attention CNN Mean PSNR    : {mean_attention:.4f} dB (Gain over Bicubic: +{mean_attention - mean_bicubic:.4f} dB)")
    print(f"Attention vs Baseline Delta: {mean_attention - mean_baseline:+.4f} dB")
    print("=" * 60)

    # Generate 5-panel comparison image
    # LR (NN) | Bicubic | Baseline | Attention | HR
    lr_disp = TF.resize(
        first_sample["lr"],
        [256, 256],
        interpolation=InterpolationMode.NEAREST,
    ).clamp(0.0, 1.0)

    comparison_grid = torch.cat(
        [
            lr_disp,
            first_sample["bicubic"],
            first_sample["baseline"],
            first_sample["attention"],
            first_sample["hr"],
        ],
        dim=-1,
    )

    out_comparison_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img = TF.to_pil_image(comparison_grid)
    pil_img.save(out_comparison_path)
    print(f"\nSaved 5-panel comparison to: {out_comparison_path}")
    print(f"Sample Image ID: {first_sample['image_id']}")
    print(f"  Bicubic PSNR   : {first_sample['bic_p']:.2f} dB")
    print(f"  Baseline PSNR  : {first_sample['base_p']:.2f} dB")
    print(f"  Attention PSNR : {first_sample['attn_p']:.2f} dB")


if __name__ == "__main__":
    main()
