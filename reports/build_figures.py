"""Rebuild the report figures from recorded metrics and the CC0 face example."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "images"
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
    labels = [
        "LR thật 128 x 128",
        "Bicubic x4",
        "SwinIR 30k (EMA)",
        "SwinIR fine-tune 5k (EMA)",
    ]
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


def celebahq_test_examples() -> None:
    """Export the first three deterministic test examples at a readable report size."""
    source_path = ROOT / "runs" / "phase_e4b_test" / "visual_comparison_grid.png"
    summary_path = ROOT / "runs" / "phase_e4b_test" / "summary.json"
    selected_ids = json.loads(summary_path.read_text(encoding="utf-8"))["visual_selection"]["selected_ids"][:3]
    with Image.open(source_path) as source:
        grid = source.convert("RGB")
    if grid.size != (1536, 1752):
        raise ValueError(f"Unexpected CelebAMask-HQ test grid size: {grid.size}")

    row_height = grid.height // 6
    cropped = grid.crop((0, 0, grid.width, row_height * 3))
    draw = ImageDraw.Draw(cropped)
    header_font = ImageFont.load_default()
    for row_idx, image_id in enumerate(selected_ids):
        y0 = row_idx * row_height
        draw.rectangle((1280, y0, 1535, y0 + 35), fill=(28, 28, 28))
        draw.text((1288, y0 + 10), f"Target HR (ID {image_id})", fill=(240, 240, 240), font=header_font)
    cropped.save(OUT / "celebahq_test_grid.png", optimize=True)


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
    ax.set_ylabel("PSNR fine-tune 5k - SwinIR 30k (dB)", fontsize=10)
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
    box(4.45, 2.25, 2.0, "Mô hình x4", "CNN / SwinIR")
    box(6.8, 2.25, 1.35, "SR 256", "dự đoán")
    box(8.5, 2.25, 1.35, "Đối chiếu", "PSNR / SSIM", "#eef5e6")
    for a, b in [(1.8, 2.1), (4.1, 4.45), (6.45, 6.8), (8.15, 8.5)]:
        arrow(a, 2.62, b, 2.62)
    box(0.1, 0.52, 3.15, "LR chụp thật", "crop 64/128; không có HR", "#fff5e6")
    box(4.45, 0.52, 2.0, "Mô hình x4", "SwinIR 30k / fine-tune 5k")
    box(6.8, 0.52, 3.05, "Quan sát trực quan", "không tính PSNR/SSIM", "#fff5e6")
    arrow(3.25, 0.89, 4.45, 0.89)
    arrow(6.45, 0.89, 6.8, 0.89)
    fig.tight_layout()
    fig.savefig(OUT / "evaluation_pipeline.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cc0_example()
    celebahq_test_examples()
    robustness_chart()
    pipeline()
    print("Saved report figures in", OUT)
