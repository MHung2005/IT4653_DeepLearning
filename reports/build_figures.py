"""Rebuild the report figures from recorded metrics and the CC0 face example."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "Noto Sans"
plt.rcParams["axes.unicode_minus"] = False


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)


def cc0_example() -> None:
    base = ROOT / "runs/real_lr_e4c/native128_practical"
    paths = [
        base / "crops/native128_10.png",
        base / "e3_vs_5k/native128_10_bicubic.png",
        base / "e3_vs_5k/native128_10_e3.png",
        base / "e3_vs_5k/native128_10_finetune_5k.png",
    ]
    labels = ["LR thật 128 x 128", "Bicubic x4", "FaceSwinIR E3 EMA", "Fine-tune 5k EMA"]
    canvas = Image.new("RGB", (1056, 1096), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (path, label) in enumerate(zip(paths, labels)):
        with Image.open(path) as source:
            image = source.convert("RGB")
        if index == 0:
            image = image.resize((512, 512), Image.Resampling.NEAREST)
        assert image.size == (512, 512), path
        x = 16 + (index % 2) * 528
        y = 16 + (index // 2) * 540
        draw.text((x, y), label, font=font(19), fill="#17202c")
        canvas.paste(image, (x, y + 28))
    canvas.save(OUT / "cc0_real_lr_comparison.png", optimize=True)


def robustness_chart() -> None:
    source = json.loads(
        (ROOT / "runs/phase_e4_finetune_5k/benchmark_eval/step_5000/"
         "sparnethd_256_val_paired_summary.json").read_text()
    )["presets_summary"]
    keys = ["track_a", "sparnethd_mild", "sparnethd_medium", "sparnethd_severe"]
    labels = ["Track A\nbicubic", "Blur/noise/JPEG\nnhẹ", "Blur/noise/JPEG\nvừa", "Blur/noise/JPEG\nnặng"]
    values = [source[key]["delta_psnr_mean"] for key in keys]
    fig, ax = plt.subplots(figsize=(8.5, 3.2), dpi=180)
    bars = ax.bar(range(4), values, color=["#9aa4af", "#245b83", "#245b83", "#245b83"], width=0.64)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(range(4), labels, fontsize=10)
    ax.set_ylabel("PSNR 5k - E3 (dB)", fontsize=10)
    ax.set_ylim(-0.55, 2.05)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + (0.07 if value >= 0 else -0.13),
                f"{value:+.3f}", ha="center", va="center", fontsize=10, fontweight="bold")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "robustness_delta.png", bbox_inches="tight")
    plt.close(fig)


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 3.2), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    def box(x: float, y: float, w: float, title: str, subtitle: str, color: str = "#eaf1f6") -> None:
        rect = FancyBboxPatch((x, y), w, 0.74, boxstyle="round,pad=0.08,rounding_size=0.08",
                              linewidth=1, edgecolor="#7892a6", facecolor=color)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + 0.48, title, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x + w / 2, y + 0.20, subtitle, ha="center", va="center", fontsize=8)

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=12,
                                     linewidth=1.25, color="#4e6272"))

    box(0.1, 2.25, 1.7, "HR 256 x 256", "CelebAMask-HQ")
    box(2.1, 2.25, 2.0, "Tạo LR", "Track A / SPARNetHD")
    box(4.45, 2.25, 2.0, "Mô hình x4", "CNN / FaceSwinIR")
    box(6.8, 2.25, 1.35, "SR 256", "dự đoán")
    box(8.5, 2.25, 1.35, "Đối chiếu", "PSNR / SSIM", "#eef5e6")
    for a, b in [(1.8, 2.1), (4.1, 4.45), (6.45, 6.8), (8.15, 8.5)]:
        arrow(a, 2.62, b, 2.62)
    box(0.1, 0.52, 3.15, "LR chụp thật", "crop 64/128; không có HR", "#fff5e6")
    box(4.45, 0.52, 2.0, "Mô hình x4", "E3 / fine-tune 5k")
    box(6.8, 0.52, 3.05, "Quan sát trực quan", "không tính PSNR/SSIM", "#fff5e6")
    arrow(3.25, 0.89, 4.45, 0.89)
    arrow(6.45, 0.89, 6.8, 0.89)
    fig.tight_layout()
    fig.savefig(OUT / "evaluation_pipeline.png", bbox_inches="tight")
    plt.close(fig)


def architecture_overview() -> None:
    """Show the shared input/output and the feature-processing difference."""
    fig, ax = plt.subplots(figsize=(10, 3.5), dpi=190)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.5)
    ax.axis("off")
    rows = [
        (2.70, "ResidualSmall", "Conv 3×3", "6 residual block\n48 kênh", "PixelShuffle ×4"),
        (1.73, "FaceAttnSR", "Conv 3×3", "6 residual block\n+ spatial attention", "PixelShuffle ×4"),
        (0.76, "FaceSwinIR", "Conv đầu", "6 RSTB × 6 block\nwindow / shifted window", "PixelShuffle ×4"),
    ]
    def box(x, y, w, h, label, color, fontsize=8.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.06",
                                    linewidth=0.8, edgecolor="#8296a4", facecolor=color))
        ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=fontsize)
    for y, name, shallow, deep, up in rows:
        ax.text(0.03, y + 0.36, name, fontsize=9.2, fontweight="bold", va="center")
        box(1.70, y, 1.13, .73, "LR\n64×64", "#f0f3f6")
        box(3.17, y, 1.23, .73, shallow, "#e7f0f7")
        box(4.74, y, 2.25, .73, deep, "#e6eef8" if name == "FaceSwinIR" else "#eaf4eb")
        box(7.32, y, 1.28, .73, up, "#e7f0f7", fontsize=8.2)
        box(8.93, y, .99, .73, "Δ + bicubic\n= SR 256×256", "#fff3dd", fontsize=7.7)
        for left, right in ((2.83, 3.17), (4.40, 4.74), (6.99, 7.32), (8.60, 8.93)):
            ax.add_patch(FancyArrowPatch((left, y + .365), (right, y + .365),
                                         arrowstyle="->", mutation_scale=9, linewidth=1, color="#536b7b"))
    fig.tight_layout(pad=.3)
    fig.savefig(OUT / "architecture_overview.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cc0_example()
    robustness_chart()
    pipeline()
    architecture_overview()
    print("Saved report figures in", OUT)
