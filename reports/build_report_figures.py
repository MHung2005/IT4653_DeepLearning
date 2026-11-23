"""Generate verified, high-resolution Vietnamese figures for the IT4653 technical report."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_ROOT = Path(os.environ.get("FACE_SR_RUNS_ROOT", REPO_ROOT / "runs")).resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.app import FaceSRDemoEngine, load_verified_model, resolve_device  # noqa: E402
from face_sr.degradation import (  # noqa: E402
    LR_SIZE,
    HR_SIZE,
    TIER_SPECS,
    TRAIN_TIER_WEIGHTS,
    degrade_hr512_to_lr128_uint8,
    to_model_tensor_11,
)
from face_sr.evaluation import RGB_CROP_BORDER, bicubic, rgb_image  # noqa: E402
from face_sr.hifacegan import per_image_batchnorm  # noqa: E402
from face_sr.metrics import psnr_rgb, ssim_rgb  # noqa: E402

OUT_DIR = REPO_ROOT / "reports" / "images"
SAMPLES_DIR = RUNS_ROOT / "report_samples"
CELEBA_REF_IMG_DIR = Path(os.environ.get("CELEBA_REF_IMG_DIR", REPO_ROOT / "data/CelebAMask-HQ/CelebA-HQ-img"))

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

MODEL_COLORS = {
    "bicubic": "#64748b",
    "sparnet": "#2563eb",
    "hifacegan": "#d97706",
    "psfrgan": "#059669",
}
MODEL_LABELS = {
    "bicubic": "Bicubic ×4",
    "sparnet": "SPARNet-x4",
    "hifacegan": "HiFaceGAN-x4",
    "psfrgan": "PSFRGAN-x4",
}


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    facecolor: str = "#eff6ff",
    edgecolor: str = "#2563eb",
    textcolor: str = "#0f172a",
    fontsize: float = 9.0,
    bold: bool = False,
    lw: float = 1.4,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=textcolor,
        linespacing=1.28,
    )


def _draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = "#334155",
    label: str | None = None,
    label_dx: float = 0.0,
    label_dy: float = 0.0,
    rad: float = 0.0,
    lw: float = 1.4,
    ls: str = "-",
) -> None:
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(arrow)
    if label:
        ax.text(
            (x1 + x2) / 2.0 + label_dx,
            (y1 + y2) / 2.0 + label_dy,
            label,
            ha="center",
            va="center",
            fontsize=8.0,
            color=color,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )


def _load_png_pair(tier_dir: str, split_name: str, numeric_id: str) -> tuple[Image.Image, Image.Image]:
    lr_path = SAMPLES_DIR / tier_dir / "lr" / f"celebamask_hq__{numeric_id}.png"
    hr_path = SAMPLES_DIR / tier_dir / "hr" / f"celebamask_hq__{numeric_id}.png"
    with Image.open(lr_path) as lr_f:
        lr = lr_f.convert("RGB")
    with Image.open(hr_path) as hr_f:
        hr = hr_f.convert("RGB")
    return lr, hr


def _run_model_on_lr(model: torch.nn.Module | None, lr_img: Image.Image, device: torch.device) -> Image.Image:
    lr_t = to_model_tensor_11(lr_img)
    with torch.inference_mode():
        if model is None:
            pred = bicubic(lr_t)
        else:
            pred = model(lr_t[None].to(device))[0].cpu()
    return rgb_image(((pred + 1.0) / 2.0).clamp(0.0, 1.0))


def _metrics_vs_hr(pred_img: Image.Image, hr_img: Image.Image) -> tuple[float, float]:
    pred_01 = ((to_model_tensor_11(pred_img) + 1.0) / 2.0).clamp(0.0, 1.0)
    hr_01 = ((to_model_tensor_11(hr_img) + 1.0) / 2.0).clamp(0.0, 1.0)
    return (
        psnr_rgb(pred_01, hr_01, crop=RGB_CROP_BORDER),
        ssim_rgb(pred_01, hr_01, crop=RGB_CROP_BORDER),
    )


def _dark_abs_error_255(pred_img: Image.Image, hr_img: Image.Image) -> float:
    pred_arr = np.asarray(pred_img, dtype=np.float32) / 255.0
    hr_arr = np.asarray(hr_img, dtype=np.float32) / 255.0
    y_pred = 0.299 * pred_arr[:, :, 0] + 0.587 * pred_arr[:, :, 1] + 0.114 * pred_arr[:, :, 2]
    y_hr = 0.299 * hr_arr[:, :, 0] + 0.587 * hr_arr[:, :, 1] + 0.114 * hr_arr[:, :, 2]
    mask = y_hr < 0.2
    if not np.any(mask):
        return 0.0
    return float(np.abs(y_pred[mask] - y_hr[mask]).mean() * 255.0)


def _read_csv_row(csv_path: Path, sample_id: str) -> dict[str, float]:
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["id"] == sample_id:
                return {
                    k: float(v)
                    for k, v in row.items()
                    if k != "id" and v != ""
                }
    raise KeyError(f"{sample_id} not found in {csv_path}")


def _crop_zoom(img: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    return img.crop(box).resize((HR_SIZE, HR_SIZE), Image.Resampling.NEAREST)


def build_ch1_problem_scale(engine_b: FaceSRDemoEngine) -> None:
    lr, hr = _load_png_pair("test_medium", "test", "15535")
    lr_near = lr.resize((HR_SIZE, HR_SIZE), Image.Resampling.NEAREST)
    bic = _run_model_on_lr(None, lr, engine_b.device)
    psfr = _run_model_on_lr(engine_b.models["psfrgan"], lr, engine_b.device)
    row_bic = _read_csv_row(RUNS_ROOT / "track_b_b4_v1/bicubic/test_medium_bicubic.csv", "celebamask_hq:15535")
    row_psfr = _read_csv_row(RUNS_ROOT / "track_b_b4_v1/psfrgan/test_medium_psfrgan.csv", "celebamask_hq:15535")

    crop_box = (128, 170, 344, 340)  # Eye/nose/upper cheek detail region
    panels = [
        ("LR 128×128 (Nearest 4×)\n16.384 điểm ảnh", lr_near),
        (
            f"Bicubic ×4 (512×512)\nPSNR {row_bic['psnr_rgb']:.2f} dB | SSIM {row_bic['ssim_rgb']:.3f}",
            bic,
        ),
        (
            f"PSFRGAN-x4 Track B (512×512)\nPSNR {row_psfr['psnr_rgb']:.2f} dB | LPIPS {row_psfr['lpips']:.3f}",
            psfr,
        ),
        ("HR tham chiếu (512×512)\n262.144 điểm ảnh (gốc CelebA-HQ)", hr),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13.6, 7.6), dpi=240)
    plt.subplots_adjust(hspace=0.28, wspace=0.08)
    for col, (title, img) in enumerate(panels):
        axes[0, col].imshow(img)
        axes[0, col].add_patch(
            Rectangle(
                (crop_box[0], crop_box[1]),
                crop_box[2] - crop_box[0],
                crop_box[3] - crop_box[1],
                linewidth=1.8,
                edgecolor="#ef4444",
                facecolor="none",
            )
        )
        axes[0, col].set_title(title, fontsize=10, fontweight="bold", pad=6)
        axes[0, col].axis("off")

        zoom = img.crop(crop_box)
        axes[1, col].imshow(zoom)
        axes[1, col].set_title("Phóng to vùng mắt & mũi", fontsize=9, color="#334155", pad=5)
        axes[1, col].axis("off")

    fig.suptitle(
        "Bài toán Siêu phân giải Khuôn mặt 128×128 → 512×512 (×4) trên mẫu test_medium (celebamask_hq:15535)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(OUT_DIR / "ch1_problem_scale.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def build_ch2_pipeline_overview() -> None:
    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=240)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.96,
        "Sơ đồ tổng thể Pipeline Thực nghiệm: Nhánh Track A (Bicubic L1) và Nhánh Track B (B1 → B4)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )

    # Shared source block
    _draw_box(
        ax,
        0.02,
        0.42,
        0.16,
        0.22,
        "CelebAMask-HQ\n30.000 ảnh (1024→512)\n\nTrain: 24.183\nVal: 2.993 | Test: 2.824\n(tách theo ảnh, bs=1)",
        facecolor="#f8fafc",
        edgecolor="#475569",
        fontsize=8.8,
        bold=True,
    )

    # Track A (top)
    _draw_box(ax, 0.23, 0.72, 0.17, 0.16, "Track A: LR Clean\nBicubic 512→128\n(Pillow BICUBIC)", facecolor="#eff6ff", edgecolor="#2563eb", fontsize=8.8)
    _draw_box(ax, 0.45, 0.72, 0.24, 0.16, "Huấn luyện L1 thuần (raw)\nSPARNet 25k | HiFaceGAN 10k\nPSFR-FPN 10k + Gen 10k\n(Không GAN, không EMA)", facecolor="#dbeafe", edgecolor="#1d4ed8", fontsize=8.6)
    _draw_box(ax, 0.75, 0.72, 0.22, 0.16, "Đánh giá Test Clean\nn = 2.824 ảnh\nPSNR / SSIM / LPIPS\n(PSFRGAN 32,66 dB)", facecolor="#eff6ff", edgecolor="#2563eb", fontsize=8.6, bold=True)

    _draw_arrow(ax, 0.18, 0.56, 0.23, 0.80, color="#2563eb", lw=1.6)
    _draw_arrow(ax, 0.40, 0.80, 0.45, 0.80, color="#2563eb", lw=1.6)
    _draw_arrow(ax, 0.69, 0.80, 0.75, 0.80, color="#2563eb", lw=1.6)

    # Track B (bottom)
    _draw_box(ax, 0.23, 0.34, 0.17, 0.22, "Track B Degradation\n(track_b_v1, 5 chặng)\nGaussian + Motion +\nResize + Noise + JPEG\nClean/Mild/Med/Sev", facecolor="#ecfdf5", edgecolor="#059669", fontsize=8.4)
    _draw_box(ax, 0.44, 0.45, 0.15, 0.14, "B1: Hiệu chỉnh λ_pcp\n& Probe + Đóng băng\nval256 / test_2824×3", facecolor="#f0fdf4", edgecolor="#16a34a", fontsize=8.3)
    _draw_box(ax, 0.44, 0.22, 0.15, 0.14, "B2: Zero-shot Baseline\nCheckpoint Track A\ntrên val256 (768 mẫu)", facecolor="#fefce8", edgecolor="#ca8a04", fontsize=8.3)
    _draw_box(ax, 0.63, 0.26, 0.16, 0.29, "B3: Fine-tune 25k\nLoss: L1 + λ_pcp·VGG19\nCosineAnnealingLR\nVal 1k bước: chọn\nmin macro LPIPS (raw)\nSPARNet 21k | PSFR 21k\nHiFaceGAN 25k", facecolor="#dcfce7", edgecolor="#15803d", fontsize=8.1)
    _draw_box(ax, 0.82, 0.26, 0.16, 0.29, "B4: Đánh giá Test cuối\n8.472 lượt / mô hình\n(Mild + Med + Sev)\nPSNR / SSIM / LPIPS\n+ Chẩn đoán BN\n(riêng val256)", facecolor="#d1fae5", edgecolor="#047857", fontsize=8.2, bold=True)

    _draw_arrow(ax, 0.18, 0.50, 0.23, 0.45, color="#059669", lw=1.6)
    _draw_arrow(ax, 0.40, 0.48, 0.44, 0.52, color="#059669", lw=1.5)
    _draw_arrow(ax, 0.40, 0.40, 0.44, 0.29, color="#ca8a04", lw=1.5)
    _draw_arrow(ax, 0.59, 0.51, 0.63, 0.45, color="#15803d", lw=1.5)
    _draw_arrow(ax, 0.59, 0.30, 0.63, 0.36, color="#15803d", lw=1.5)
    _draw_arrow(ax, 0.79, 0.40, 0.82, 0.40, color="#047857", lw=1.7)
    # Track A init -> B3 init arrow
    _draw_arrow(ax, 0.57, 0.72, 0.71, 0.55, color="#7c3aed", label="Khởi tạo trọng số từ Track A", label_dx=0.07, label_dy=0.02, ls="--", lw=1.4)

    # Inference box at bottom
    _draw_box(
        ax,
        0.23,
        0.04,
        0.75,
        0.12,
        "Suy luận thống nhất 128×128 → 512×512 (Demo Gradio & Báo cáo): cùng 1 tensor LR [-1, 1]\n"
        "Bicubic ×4 (baseline) | SPARNet-x4 (trực tiếp 128→512) | HiFaceGAN-x4 (nội suy 512 bên trong) | PSFRGAN-x4 (ParseNet FPN + Generator 1024)",
        facecolor="#f1f5f9",
        edgecolor="#475569",
        fontsize=8.6,
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "ch2_pipeline_overview.png", dpi=240)
    plt.close(fig)


def build_ch2_model_diagrams() -> None:
    # 1. SPARNet
    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=240)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.93, "Kiến trúc SPARNet-x4 (12.018.709 tham số | 234 lớp BatchNorm | Không có Discriminator)", ha="center", va="center", fontsize=12, fontweight="bold")
    _draw_box(ax, 0.02, 0.42, 0.11, 0.24, "LR Input\n[B, 3, 128, 128]\n[-1, 1]", facecolor="#f8fafc", edgecolor="#334155", fontsize=8.5, bold=True)
    _draw_box(ax, 0.16, 0.42, 0.11, 0.24, "conv_in\nConv 3×3\n[B, 32, 128, 128]", facecolor="#eff6ff", edgecolor="#2563eb", fontsize=8.5)
    _draw_box(ax, 0.30, 0.37, 0.17, 0.34, "3 Encoder Blocks\n(down + HourGlass)\n128→64→32→16\nch: 32→64→128\nhg_depth = 4, 3, 2", facecolor="#dbeafe", edgecolor="#1d4ed8", fontsize=8.4)
    _draw_box(ax, 0.50, 0.37, 0.16, 0.34, "10 ResidualBlock\nBottleneck\n[B, 128, 16, 16]\nhg_depth = 2\n(SPAR Attention)", facecolor="#bfdbfe", edgecolor="#1e40af", fontsize=8.4, bold=True)
    _draw_box(ax, 0.69, 0.37, 0.17, 0.34, "5 Decoder Blocks\n(up + HourGlass)\n16→32→64→128→512\nch: 128→64→32\nhg_depth = 3..7", facecolor="#dbeafe", edgecolor="#1d4ed8", fontsize=8.4)
    _draw_box(ax, 0.89, 0.42, 0.09, 0.24, "out_conv\nConv 3×3×2\n[B,3,512,512]", facecolor="#eff6ff", edgecolor="#2563eb", fontsize=8.3, bold=True)
    for x1, x2 in [(0.13, 0.16), (0.27, 0.30), (0.47, 0.50), (0.66, 0.69), (0.86, 0.89)]:
        _draw_arrow(ax, x1, 0.54, x2, 0.54, color="#1d4ed8")
    _draw_box(
        ax,
        0.16,
        0.07,
        0.70,
        0.20,
        "Cơ chế trong mỗi ResidualBlock(att='spar', norm='bn'):\n"
        "• Nhánh chính: BN→ReLU→Conv3×3→BN→ReLU→Conv3×3 → nhân mặt nạ chú ý không gian HourGlass Sigmoid (M ∈ [0,1])\n"
        "• Đường tắt (shortcut): ConvLayer(..., norm='none') — KHÔNG chuẩn hóa BN trên nhánh tắt (khớp chỉnh sửa in_size=128→512)",
        facecolor="#f8fafc",
        edgecolor="#64748b",
        fontsize=8.3,
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "ch2_sparnet_arch.png", dpi=240)
    plt.close(fig)

    # 2. HiFaceGAN
    fig, ax = plt.subplots(figsize=(13.5, 5.5), dpi=240)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.93, "Kiến trúc HiFaceGAN-x4 (ngf=48 | 79.873.084 tham số | 18 SyncBN affine=False + 11 Custom InstanceNorm)", ha="center", va="center", fontsize=11.5, fontweight="bold")
    _draw_box(ax, 0.02, 0.43, 0.11, 0.24, "LR Input\n[B, 3, 128, 128]\nBicubic nội bộ\n→ [B, 3, 512, 512]", facecolor="#f8fafc", edgecolor="#334155", fontsize=8.1, bold=True)
    _draw_box(ax, 0.16, 0.38, 0.23, 0.34, "CAS Encoder (6 mức)\nConv+IN+ReLU (@512, 48ch)\n+ 5× [SimplifiedLIP(lip2d)\n   + Conv + IN]\nBản đồ: 48@512 → 768@16", facecolor="#fef3c7", edgecolor="#d97706", fontsize=8.2)
    _draw_box(ax, 0.43, 0.43, 0.15, 0.24, "Latent SPADE\nSPADEResBlock\n[B, 768, 16, 16]\nkhởi tạo trạng thái", facecolor="#fde68a", edgecolor="#b45309", fontsize=8.2, bold=True)
    _draw_box(ax, 0.62, 0.38, 0.23, 0.34, "5-Stage SPADE Decoder\n(upsample + SPADEResBlock)\n768→768→384→192→96→48\n16→32→64→128→256→512\nSyncBN(affine=False) + SN", facecolor="#fef3c7", edgecolor="#d97706", fontsize=8.0)
    _draw_box(ax, 0.88, 0.43, 0.10, 0.24, "to_rgbs[3]\nConv + Tanh\n[B,3,512,512]\n(phase=3)", facecolor="#fffbeb", edgecolor="#b45309", fontsize=8.1, bold=True)
    for x1, x2 in [(0.13, 0.16), (0.39, 0.43), (0.58, 0.62), (0.85, 0.88)]:
        _draw_arrow(ax, x1, 0.55, x2, 0.55, color="#b45309")
    _draw_arrow(ax, 0.28, 0.72, 0.73, 0.72, color="#b45309", label="Điều kiện đa mức Encoder → SPADE (có norm_s trên shortcut)", label_dy=0.055, rad=-0.12)
    _draw_box(
        ax,
        0.10,
        0.06,
        0.82,
        0.22,
        "Điểm kỹ thuật then chốt ảnh hưởng định lượng:\n"
        "1. lip2d ép exp(logit.float()) ở FP32 và clamp max=12 (kiểm chứng B1: 0 NaN/Inf dưới AMP).\n"
        "2. 18 lớp SynchronizedBatchNorm2d(affine=False) bên trong SPADE (kể cả norm_s ở nhánh shortcut khi fin ≠ fout) được train với batch_size=1:\n"
        "   running_mean/var lệch mạnh so với thống kê từng ảnh (Saved BN 19,47 dB vs Per-image BN trên val256 26,30 dB).",
        facecolor="#fffbeb",
        edgecolor="#d97706",
        fontsize=8.2,
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "ch2_hifacegan_arch.png", dpi=240)
    plt.close(fig)

    # 3. PSFRGAN
    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=240)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.94, "Kiến trúc PSFRGAN-x4 (63.786.457 tham số = ParseNet 17.829.462 + Generator 45.956.995)", ha="center", va="center", fontsize=11.5, fontweight="bold")
    _draw_box(ax, 0.02, 0.45, 0.12, 0.25, "LR Input\n[B, 3, 128, 128]\nBicubic →\n[B, 3, 512, 512]", facecolor="#f8fafc", edgecolor="#334155", fontsize=8.2, bold=True)
    _draw_box(ax, 0.18, 0.63, 0.27, 0.23, "Stage 1: ParseNet (PSFR-FPN-x4)\n17.829.462 tham số | 36 BN | min_feat_size=16\nEncoder 512→16 + 10 ResBlock + U-Net FPN\nTrain riêng 10k (CE+L1), ĐÓNG BĂNG (.eval())", facecolor="#ecfdf5", edgecolor="#059669", fontsize=8.0)
    _draw_box(ax, 0.48, 0.63, 0.14, 0.23, "Mặt nạ phân vùng\nlogits [B,19,512,512]\n→ argmax + one_hot\n[B, 19, 512, 512]", facecolor="#d1fae5", edgecolor="#047857", fontsize=8.0)
    _draw_box(ax, 0.48, 0.30, 0.14, 0.22, "Ghép điều kiện\nconcat(Bicubic, Parse)\n[B, 22, 512, 512]", facecolor="#ecfdf5", edgecolor="#059669", fontsize=8.0, bold=True)
    _draw_box(ax, 0.18, 0.22, 0.22, 0.20, "Hằng số học được\nconst_input\n[1, 1024, 16, 16]\n(32×16×16→1024ch)", facecolor="#f0fdf4", edgecolor="#16a34a", fontsize=8.0)
    _draw_box(ax, 0.66, 0.30, 0.21, 0.36, "Stage 2: PSFRGenerator\n45.956.995 tham số | 0 BN | 12 IN\n5× SPADEResBlock (InstanceNorm2d\naffine=False + spectral_norm)\n1024@16 → 512@32 → ... → 32@512", facecolor="#a7f3d0", edgecolor="#047857", fontsize=8.0, bold=True)
    _draw_box(ax, 0.90, 0.36, 0.08, 0.24, "out_conv\n+ Tanh()\n[B,3,512,512]", facecolor="#ecfdf5", edgecolor="#047857", fontsize=8.1, bold=True)

    _draw_arrow(ax, 0.14, 0.61, 0.18, 0.72, color="#059669")
    _draw_arrow(ax, 0.14, 0.53, 0.48, 0.46, color="#059669", label="3 kênh RGB (Bicubic)", label_dy=0.025)
    _draw_arrow(ax, 0.45, 0.74, 0.48, 0.74, color="#047857")
    _draw_arrow(ax, 0.55, 0.63, 0.55, 0.52, color="#047857")
    _draw_arrow(ax, 0.40, 0.32, 0.48, 0.37, color="#16a34a")
    _draw_arrow(ax, 0.62, 0.41, 0.66, 0.46, color="#047857")
    _draw_arrow(ax, 0.87, 0.48, 0.90, 0.48, color="#047857")
    _draw_box(
        ax,
        0.10,
        0.04,
        0.82,
        0.16,
        "Lý do vượt trội và ổn định: Generator hoàn toàn dùng InstanceNorm2d(affine=False) (0 lớp BatchNorm động) nên miễn nhiễm với batch_size=1 drift;\n"
        "mặt nạ 19 lớp ngữ nghĩa từ ParseNet neo giữ đường nét mắt/môi/lông mày rõ ngay cả khi ảnh LR bị mờ và nhiễu nặng.",
        facecolor="#f0fdf4",
        edgecolor="#059669",
        fontsize=8.3,
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "ch2_psfrgan_arch.png", dpi=240)
    plt.close(fig)


def build_ch3_degradation_pipeline() -> None:
    lr_mild_ref, hr = _load_png_pair("test_mild", "test", "1816")
    lr_med_ref, _ = _load_png_pair("test_medium", "test", "1816")
    lr_clean, _ = degrade_hr512_to_lr128_uint8(hr, 40101, 0, "celebamask_hq:1816", forced_tier="clean")
    lr_mild_gen, _ = degrade_hr512_to_lr128_uint8(hr, 40101, 0, "celebamask_hq:1816", forced_tier="mild")
    lr_med_gen, _ = degrade_hr512_to_lr128_uint8(hr, 40201, 0, "celebamask_hq:1816", forced_tier="medium")
    lr_sev_gen, _ = degrade_hr512_to_lr128_uint8(hr, 40301, 0, "celebamask_hq:1816", forced_tier="severe")

    # Verify deterministic exact match against downloaded frozen PNGs
    assert np.array_equal(np.asarray(lr_mild_gen), np.asarray(lr_mild_ref)), "test_mild 1816 mismatch"
    assert np.array_equal(np.asarray(lr_med_gen), np.asarray(lr_med_ref)), "test_medium 1816 mismatch"

    fig = plt.figure(figsize=(14, 7.6), dpi=240)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.05, 1.3], hspace=0.22, wspace=0.10)

    ax_flow = fig.add_subplot(gs[0, :])
    ax_flow.set_xlim(0, 1)
    ax_flow.set_ylim(0, 1)
    ax_flow.axis("off")
    ax_flow.text(0.5, 0.92, "Chuỗi suy giảm xác định 5 chặng track_b_v1 (base_seed + epoch + image_id → PCG64)", ha="center", va="center", fontsize=12, fontweight="bold")
    mild_s, med_s, sev_s = TIER_SPECS["mild"], TIER_SPECS["medium"], TIER_SPECS["severe"]
    w_map = dict(TRAIN_TIER_WEIGHTS)
    stages = [
        ("HR 512×512\nRGB uint8", "#f8fafc", "#475569"),
        (
            f"1. Gaussian Blur\n(reflect padding)\np={mild_s['p_gblur']:.2f}/{med_s['p_gblur']:.2f}/{sev_s['p_gblur']:.2f}",
            "#eff6ff",
            "#2563eb",
        ),
        (
            f"2. Motion Blur\n+ quantize uint8\np={mild_s['p_mblur']:.2f}/{med_s['p_mblur']:.2f}/{sev_s['p_mblur']:.2f}",
            "#eff6ff",
            "#2563eb",
        ),
        (
            f"3. Mid + Final\nResize → 128×128\np={mild_s['p_mid_resize']:.2f}/{med_s['p_mid_resize']:.2f}/{sev_s['p_mid_resize']:.2f}",
            "#fef3c7",
            "#d97706",
        ),
        (
            f"4. Additive Gauss\nNoise (no Poisson)\nσ∈[{int(mild_s['noise_sigma'][0])},{int(sev_s['noise_sigma'][1])}]",
            "#fee2e2",
            "#dc2626",
        ),
        (
            f"5. JPEG 4:2:0\n(trong bộ nhớ)\nq∈[{sev_s['jpeg_q_low']},{mild_s['jpeg_q_high_excl']-1}]",
            "#fce7f3",
            "#db2777",
        ),
    ]
    xs = [0.015, 0.18, 0.345, 0.51, 0.675, 0.84]
    for idx, ((txt, fc, ec), x0) in enumerate(zip(stages, xs)):
        _draw_box(ax_flow, x0, 0.24, 0.14, 0.46, txt, facecolor=fc, edgecolor=ec, fontsize=7.9, bold=(idx == 0))
        if idx < len(stages) - 1:
            _draw_arrow(ax_flow, x0 + 0.14, 0.47, xs[idx + 1], 0.47, color="#334155")
    ax_flow.text(
        0.5,
        0.07,
        f"Tỉ lệ train Track B: clean {int(w_map['clean']*100)}% (Bicubic trực tiếp) | "
        f"mild {int(w_map['mild']*100)}% | medium {int(w_map['medium']*100)}% | severe {int(w_map['severe']*100)}%   —   "
        "Test B4 cố định: 2.824 ảnh/mức (seed 40101 / 40201 / 40301)",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#1e293b",
        fontweight="bold",
    )

    samples = [
        ("HR 512×512 gốc\n(celebamask_hq:1816)", hr),
        ("Clean (Track A)\nBicubic 512→128", lr_clean.resize((HR_SIZE, HR_SIZE), Image.Resampling.NEAREST)),
        (
            f"Mild (seed 40101)\nσ_g∈[{mild_s['g_sigma'][0]},{mild_s['g_sigma'][1]}], q∈[{mild_s['jpeg_q_low']},{mild_s['jpeg_q_high_excl']-1}]",
            lr_mild_gen.resize((HR_SIZE, HR_SIZE), Image.Resampling.NEAREST),
        ),
        (
            f"Medium (seed 40201)\nσ_g∈[{med_s['g_sigma'][0]},{med_s['g_sigma'][1]}], q∈[{med_s['jpeg_q_low']},{med_s['jpeg_q_high_excl']-1}]",
            lr_med_gen.resize((HR_SIZE, HR_SIZE), Image.Resampling.NEAREST),
        ),
        (
            f"Severe (seed 40301)\nσ_g∈[{sev_s['g_sigma'][0]},{sev_s['g_sigma'][1]}], q∈[{sev_s['jpeg_q_low']},{sev_s['jpeg_q_high_excl']-1}]",
            lr_sev_gen.resize((HR_SIZE, HR_SIZE), Image.Resampling.NEAREST),
        ),
    ]
    for col, (title, img) in enumerate(samples):
        ax_img = fig.add_subplot(gs[1, col])
        ax_img.imshow(img)
        ax_img.set_title(title, fontsize=9.0, fontweight="bold")
        ax_img.axis("off")

    fig.savefig(OUT_DIR / "ch3_degradation_pipeline.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def build_ch4_b3_trajectories() -> None:
    b2 = json.loads((RUNS_ROOT / "track_b_b2_v1/reports/b2_zero_shot_report.json").read_text())
    bic = b2["methods"]["bicubic"]["macro_mean"]

    series: dict[str, dict[str, list[Any]]] = {}
    best_step = {"sparnet": 21000, "hifacegan": 25000, "psfrgan": 21000}

    for model_key in ("sparnet", "psfrgan", "hifacegan"):
        m0 = b2["methods"][model_key]["macro_mean"]
        steps = [0]
        lpips_vals = [m0["lpips_mean"]]
        psnr_vals = [m0["psnr_rgb_mean"]]
        ssim_vals = [m0["ssim_rgb_mean"]]
        for val_file in sorted((RUNS_ROOT / "track_b_b3_v1" / model_key).glob("val_step_*.json")):
            payload = json.loads(val_file.read_text())
            steps.append(int(payload["adaptation_step"]))
            lpips_vals.append(float(payload["macro_mean_lpips"]))
            psnr_vals.append(float(payload["macro_mean_psnr_rgb"]))
            ssim_vals.append(float(payload["macro_mean_ssim_rgb"]))
        series[model_key] = {
            "steps": steps,
            "lpips": lpips_vals,
            "psnr": psnr_vals,
            "ssim": ssim_vals,
        }

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=240)
    metric_specs = [
        ("lpips", "Macro LPIPS trên val256 (↓ tốt hơn)", bic["lpips_mean"], True),
        ("psnr", "Macro PSNR RGB trên val256 (dB ↑ tốt hơn)", bic["psnr_rgb_mean"], False),
        ("ssim", "Macro SSIM RGB trên val256 (↑ tốt hơn)", bic["ssim_rgb_mean"], False),
    ]

    for ax, (m_key, title, bic_val, is_lpips) in zip(axes, metric_specs):
        ax.axhline(bic_val, color=MODEL_COLORS["bicubic"], linestyle="--", linewidth=1.6, label=f"Bicubic ({bic_val:.4f})")
        for model_key in ("psfrgan", "sparnet", "hifacegan"):
            s = series[model_key]
            steps_k = [x / 1000.0 for x in s["steps"]]
            vals = s[m_key]
            ax.plot(
                steps_k,
                vals,
                color=MODEL_COLORS[model_key],
                linewidth=2.0,
                marker="o",
                markersize=3.2,
                label=MODEL_LABELS[model_key],
            )
            b_step = best_step[model_key]
            idx = s["steps"].index(b_step)
            ax.scatter(
                [b_step / 1000.0],
                [vals[idx]],
                color=MODEL_COLORS[model_key],
                edgecolor="black",
                s=95,
                marker="*",
                zorder=5,
            )
            # Annotate missing step 7000 for PSFRGAN on LPIPS panel
            if model_key == "psfrgan" and is_lpips:
                ax.annotate(
                    "Khuyết val step 7k\n(restart container)",
                    xy=(7.0, 0.309),
                    xytext=(8.6, 0.365),
                    fontsize=7.8,
                    color="#047857",
                    arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.0},
                )

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Bước adaptation B3 (×1.000 bước, 0 = Zero-shot B2)", fontsize=9.2)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.set_xlim(-0.5, 25.8)

    axes[0].legend(loc="upper right", fontsize=8.3, frameon=True)
    fig.suptitle(
        "Quỹ đạo hội tụ B3 trên val256 (768 mẫu = 256×3 mức suy giảm) — Ngôi sao (★) đánh dấu checkpoint chọn (min LPIPS)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "ch4_b3_trajectories.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def build_ch4_b4_metrics_bars() -> None:
    ta = json.loads((RUNS_ROOT / "final_test_2824_v1/comparison_test2824.json").read_text())["methods"]
    b4 = json.loads((RUNS_ROOT / "track_b_b4_v1/reports/b4_final_test_report.json").read_text())["methods"]

    regimes = [
        ("Track A\n(Clean)", lambda m: {
            "psnr": ta[m]["psnr_rgb_mean"],
            "ssim": ta[m]["ssim_rgb_mean"],
            "lpips": ta[m]["lpips_mean"],
        }),
        ("Track B\nMild", lambda m: {
            "psnr": b4[m]["per_tier"]["test_mild"]["psnr_rgb_mean"],
            "ssim": b4[m]["per_tier"]["test_mild"]["ssim_rgb_mean"],
            "lpips": b4[m]["per_tier"]["test_mild"]["lpips_mean"],
        }),
        ("Track B\nMedium", lambda m: {
            "psnr": b4[m]["per_tier"]["test_medium"]["psnr_rgb_mean"],
            "ssim": b4[m]["per_tier"]["test_medium"]["ssim_rgb_mean"],
            "lpips": b4[m]["per_tier"]["test_medium"]["lpips_mean"],
        }),
        ("Track B\nSevere", lambda m: {
            "psnr": b4[m]["per_tier"]["test_severe"]["psnr_rgb_mean"],
            "ssim": b4[m]["per_tier"]["test_severe"]["ssim_rgb_mean"],
            "lpips": b4[m]["per_tier"]["test_severe"]["lpips_mean"],
        }),
        ("Track B\nMacro", lambda m: {
            "psnr": b4[m]["macro_mean"]["psnr_rgb_mean"],
            "ssim": b4[m]["macro_mean"]["ssim_rgb_mean"],
            "lpips": b4[m]["macro_mean"]["lpips_mean"],
        }),
    ]

    methods = ("bicubic", "sparnet", "hifacegan", "psfrgan")
    x = np.arange(len(regimes))
    width = 0.19

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=240)
    specs = [
        ("psnr", "PSNR RGB (dB ↑ cao hơn là tốt)", (15, 36)),
        ("ssim", "SSIM RGB (↑ cao hơn là tốt)", (0.55, 0.94)),
        ("lpips", "LPIPS AlexNet (↓ thấp hơn là tốt)", (0.0, 0.66)),
    ]

    for ax, (metric, title, ylim) in zip(axes, specs):
        for i, method in enumerate(methods):
            vals = [getter(method)[metric] for _, getter in regimes]
            offset = (i - 1.5) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                color=MODEL_COLORS[method],
                label=MODEL_LABELS[method] if metric == "lpips" else None,
                edgecolor="white",
                linewidth=0.6,
            )
            for bar, val in zip(bars, vals):
                fmt = f"{val:.1f}" if metric == "psnr" else f"{val:.2f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + (0.25 if metric == "psnr" else 0.008),
                    fmt,
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([r[0] for r in regimes], fontsize=8.8)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.55)

    axes[2].legend(loc="upper left", fontsize=8.4, frameon=True)
    fig.suptitle(
        "So sánh định lượng trên tập Test chuẩn hóa CelebAMask-HQ (n = 2.824 ảnh/mức; Macro = trung bình 8.472 lượt/mô hình)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "ch4_b4_metrics_bars.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def build_ch4_track_a_visual_zoom() -> None:
    sample_cases = [
        ("1816", "1816 (kính mắt & nền tối)", (145, 175, 365, 355)),
        ("9658", "9658 (chữ & chi tiết phức tạp)", (130, 170, 350, 350)),
        ("12754", "12754 (bề mặt mịn, Bicubic rất cao)", (135, 175, 355, 355)),
    ]
    csv_map = {
        "bicubic": RUNS_ROOT / "final_test_2824_v1/bicubic_test2824.csv",
        "sparnet": RUNS_ROOT / "final_test_2824_v1/sparnet_step25000_test2824.csv",
        "hifacegan": RUNS_ROOT / "final_test_2824_v1/hifacegan_step10000_test2824.csv",
        "psfrgan": RUNS_ROOT / "final_test_2824_v1/psfrgan_step10000_test2824.csv",
    }

    nrows = len(sample_cases) * 2
    ncols = 6
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.0, 14.2), dpi=220)
    col_titles = ["LR 128 (Nearest)", "Bicubic ×4", "SPARNet 25k", "HiFaceGAN 10k", "PSFRGAN 10k", "HR 512 gốc"]

    for idx, (num_id, desc, box) in enumerate(sample_cases):
        with Image.open(CELEBA_REF_IMG_DIR / f"{num_id}.jpg") as opened:
            hr = opened.convert("RGB").resize((HR_SIZE, HR_SIZE), Image.Resampling.BICUBIC)
        lr = hr.resize((LR_SIZE, LR_SIZE), Image.Resampling.BICUBIC)
        lr_near = lr.resize((HR_SIZE, HR_SIZE), Image.Resampling.NEAREST)

        imgs: list[tuple[Image.Image, str]] = [(lr_near, desc if idx == 0 else desc)]
        for key in ("bicubic", "sparnet", "hifacegan", "psfrgan"):
            out_path = RUNS_ROOT / "final_test_2824_v1/samples_12" / key / f"celebamask_hq__{num_id}.png"
            with Image.open(out_path) as out_f:
                out_img = out_f.convert("RGB")
            row = _read_csv_row(csv_map[key], f"celebamask_hq:{num_id}")
            lbl = f"{row['psnr_rgb']:.2f} dB / {row['ssim_rgb']:.3f}\nLPIPS {row['lpips']:.3f}"
            imgs.append((out_img, lbl))
        imgs.append((hr, "Tham chiếu gốc"))

        r_full = idx * 2
        r_zoom = idx * 2 + 1
        for col, (img, sub) in enumerate(imgs):
            axes[r_full, col].imshow(img)
            if idx == 0:
                axes[r_full, col].set_title(col_titles[col], fontsize=10, fontweight="bold")
            axes[r_full, col].add_patch(
                Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], linewidth=1.4, edgecolor="#ef4444", facecolor="none")
            )
            axes[r_full, col].axis("off")

            axes[r_zoom, col].imshow(img.crop(box))
            axes[r_zoom, col].set_title(sub, fontsize=8.0, color="#1e293b", pad=3)
            axes[r_zoom, col].axis("off")

    fig.suptitle(
        "Kết quả trực quan Track A (Clean Bicubic Test 2.824 ảnh) + Vùng zoom mắt — Số liệu trích trực tiếp từ CSV Track A",
        fontsize=12.0,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT_DIR / "ch4_track_a_visual_zoom.png", dpi=220)
    plt.close(fig)


def build_ch4_track_b_visual_zoom(engine_b: FaceSRDemoEngine) -> None:
    cases = [
        ("test_medium", "25573", "Med p01 (ca tốt: 25573)", (130, 175, 350, 355)),
        ("test_medium", "15535", "Med p50 (trung vị: 15535)", (130, 175, 350, 355)),
        ("test_medium", "14754", "Med p99 (ca khó: 14754)", (130, 175, 350, 355)),
        ("test_severe", "17451", "Sev p50 (trung vị: 17451)", (135, 175, 355, 355)),
        ("test_severe", "27065", "Sev p99 (rất mờ: 27065)", (135, 175, 355, 355)),
    ]

    nrows = len(cases) * 2
    ncols = 6
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.0, 22.8), dpi=210)
    col_titles = ["LR 128 (Nearest)", "Bicubic ×4", "SPARNet B3 21k", "HiFaceGAN B3 25k\n(Saved BN)", "PSFRGAN B3 21k", "HR 512 gốc"]

    for idx, (tier, num_id, label_case, box) in enumerate(cases):
        lr, hr = _load_png_pair(tier, "test", num_id)
        lr_near = lr.resize((HR_SIZE, HR_SIZE), Image.Resampling.NEAREST)
        sample_id = f"celebamask_hq:{num_id}"

        row_items: list[tuple[Image.Image, str]] = [(lr_near, label_case)]
        for key in ("bicubic", "sparnet", "hifacegan", "psfrgan"):
            model = None if key == "bicubic" else engine_b.models[key]
            out_img = _run_model_on_lr(model, lr, engine_b.device)
            local_psnr, local_ssim = _metrics_vs_hr(out_img, hr)
            csv_path = RUNS_ROOT / f"track_b_b4_v1/{key}/{tier}_{key}.csv"
            csv_row = _read_csv_row(csv_path, sample_id)
            assert abs(local_psnr - csv_row["psnr_rgb"]) < 0.05, (
                f"PSNR mismatch on {tier}/{sample_id}/{key}: local={local_psnr:.4f} vs csv={csv_row['psnr_rgb']:.4f}"
            )
            assert abs(local_ssim - csv_row["ssim_rgb"]) < 0.005, (
                f"SSIM mismatch on {tier}/{sample_id}/{key}: local={local_ssim:.4f} vs csv={csv_row['ssim_rgb']:.4f}"
            )
            txt = f"{csv_row['psnr_rgb']:.2f} / {csv_row['ssim_rgb']:.3f}\nLPIPS {csv_row['lpips']:.3f}"
            row_items.append((out_img, txt))
        row_items.append((hr, "HR tham chiếu"))

        r_full = idx * 2
        r_zoom = idx * 2 + 1
        for col, (img, sub) in enumerate(row_items):
            axes[r_full, col].imshow(img)
            if idx == 0:
                axes[r_full, col].set_title(col_titles[col], fontsize=9.8, fontweight="bold")
            axes[r_full, col].add_patch(
                Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], linewidth=1.4, edgecolor="#ef4444", facecolor="none")
            )
            axes[r_full, col].axis("off")

            axes[r_zoom, col].imshow(img.crop(box))
            axes[r_zoom, col].set_title(sub, fontsize=8.0, color="#1e293b", pad=2.5)
            axes[r_zoom, col].axis("off")

    fig.suptitle(
        "Kết quả trực quan Track B B4 (test_medium & test_severe) — Suy luận kiểm chứng khớp CSV B4 (< 0,05 dB)",
        fontsize=12.0,
        fontweight="bold",
        y=0.996,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(OUT_DIR / "ch4_track_b_visual_zoom.png", dpi=210)
    plt.close(fig)


def build_ch4_hifacegan_bn_modes(engine_b: FaceSRDemoEngine) -> None:
    recal_ckpt = RUNS_ROOT / "checkpoints/track_b/hifacegan_25k_bn_recal.pt"
    hf_recal, _ = load_verified_model(
        "hifacegan",
        recal_ckpt,
        device=engine_b.device,
        expected_sha256="479de13e27b1f4de6dae14cb4aa794ded921b4f7fd546a457119d67d913ef7fa",
    )
    hf_saved = engine_b.models["hifacegan"]
    psfr = engine_b.models["psfrgan"]

    ids = [("4246", "val256_medium: 4246"), ("15585", "val256_medium: 15585")]
    col_titles = [
        "LR 128 (Nearest)",
        "Bicubic ×4",
        "HiFaceGAN\nSaved BN (mặc định)",
        "HiFaceGAN\nTrain-BN recal (bs=4)",
        "HiFaceGAN\nPer-image BN (bs=1)",
        "PSFRGAN-x4\n(đối chứng 0 BN)",
        "HR 512 gốc",
    ]

    fig, axes = plt.subplots(2, 7, figsize=(16.2, 6.4), dpi=220)
    plt.subplots_adjust(hspace=0.38, wspace=0.08)
    for row_idx, (num_id, case_lbl) in enumerate(ids):
        lr, hr = _load_png_pair("val256_medium", "val", num_id)
        lr_near = lr.resize((HR_SIZE, HR_SIZE), Image.Resampling.NEAREST)
        bic = _run_model_on_lr(None, lr, engine_b.device)
        out_saved = _run_model_on_lr(hf_saved, lr, engine_b.device)
        out_recal = _run_model_on_lr(hf_recal, lr, engine_b.device)
        with per_image_batchnorm(hf_saved):
            out_per_img = _run_model_on_lr(hf_saved, lr, engine_b.device)
        out_psfr = _run_model_on_lr(psfr, lr, engine_b.device)

        row_data = [
            (lr_near, case_lbl),
            (bic, _fmt_bn_sub(bic, hr)),
            (out_saved, _fmt_bn_sub(out_saved, hr)),
            (out_recal, _fmt_bn_sub(out_recal, hr)),
            (out_per_img, _fmt_bn_sub(out_per_img, hr)),
            (out_psfr, _fmt_bn_sub(out_psfr, hr)),
            (hr, "HR tham chiếu"),
        ]
        for col_idx, (img, sub) in enumerate(row_data):
            ax = axes[row_idx, col_idx]
            ax.imshow(img)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=8.8, fontweight="bold", pad=6)
            ax.set_xlabel(sub, fontsize=7.8, color="#1e293b", labelpad=5)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Chẩn đoán BatchNorm của HiFaceGAN trên val256_medium (KHÔNG thay số liệu test B4): Per-image BN loại bỏ dịch sáng nền tối",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(OUT_DIR / "ch4_hifacegan_bn_modes.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _fmt_bn_sub(pred: Image.Image, hr: Image.Image) -> str:
    p, s = _metrics_vs_hr(pred, hr)
    dark = _dark_abs_error_255(pred, hr)
    return f"PSNR {p:.2f} | SSIM {s:.3f}\n|dY|_dark={dark:.1f}/255"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")
    engine_b, _ = FaceSRDemoEngine.from_paths(track="track_b", device=device, verify_sha=True)

    print("[1/7] ch1_problem_scale.png ...")
    build_ch1_problem_scale(engine_b)
    print("[2/7] ch2_pipeline_overview.png ...")
    build_ch2_pipeline_overview()
    print("[3/7] ch2 model architectures ...")
    build_ch2_model_diagrams()
    print("[4/7] ch3_degradation_pipeline.png ...")
    build_ch3_degradation_pipeline()
    print("[5/7] ch4_b3_trajectories.png & ch4_b4_metrics_bars.png ...")
    build_ch4_b3_trajectories()
    build_ch4_b4_metrics_bars()
    print("[6/7] ch4_track_a_visual_zoom.png & ch4_track_b_visual_zoom.png ...")
    build_ch4_track_a_visual_zoom()
    build_ch4_track_b_visual_zoom(engine_b)
    print("[7/7] ch4_hifacegan_bn_modes.png ...")
    build_ch4_hifacegan_bn_modes(engine_b)

    generated = sorted(p.name for p in OUT_DIR.glob("*.png"))
    print("Generated figures:", generated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
