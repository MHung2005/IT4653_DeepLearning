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
    with Image.open(source_path) as source:
        grid = source.convert("RGB")
    if grid.size != (1536, 1752):
        raise ValueError(f"Unexpected CelebAMask-HQ test grid size: {grid.size}")

    row_height = grid.height // 6
    grid.crop((0, 0, grid.width, row_height * 3)).save(
        OUT / "celebahq_test_grid.png", optimize=True
    )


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


def architecture_overview() -> None:
    """Show the shared input/output and the feature-processing difference."""
    fig, ax = plt.subplots(figsize=(10, 3.5), dpi=190)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.5)
    ax.axis("off")
    rows = [
        (2.70, "ResidualSmall", "Conv 3×3", "6 residual block\n48 kênh", "PixelShuffle ×4"),
        (1.73, "FaceAttnSR", "Conv 3×3", "6 residual block\n+ spatial attention", "PixelShuffle ×4"),
        (0.76, "SwinIR-M thích nghi", "Conv đầu", "6 RSTB × 6 block\nwindow / shifted window", "PixelShuffle ×4"),
    ]
    def box(x, y, w, h, label, color, fontsize=8.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.06",
                                    linewidth=0.8, edgecolor="#8296a4", facecolor=color))
        ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=fontsize)
    for y, name, shallow, deep, up in rows:
        ax.text(0.03, y + 0.36, name, fontsize=9.2, fontweight="bold", va="center")
        box(1.70, y, 1.13, .73, "LR\n64×64", "#f0f3f6")
        box(3.17, y, 1.23, .73, shallow, "#e7f0f7")
        box(4.74, y, 2.25, .73, deep, "#e6eef8" if "SwinIR" in name else "#eaf4eb")
        box(7.32, y, 1.28, .73, up, "#e7f0f7", fontsize=8.2)
        box(8.93, y, .99, .73, "Δ + bicubic\n= SR 256×256", "#fff3dd", fontsize=7.7)
        for left, right in ((2.83, 3.17), (4.40, 4.74), (6.99, 7.32), (8.60, 8.93)):
            ax.add_patch(FancyArrowPatch((left, y + .365), (right, y + .365),
                                         arrowstyle="->", mutation_scale=9, linewidth=1, color="#536b7b"))
    fig.tight_layout(pad=.3)
    fig.savefig(OUT / "architecture_overview.png", bbox_inches="tight")
    plt.close(fig)


def cnn_blocks_detail() -> None:
    """Explain the exact residual and spatial-attention blocks used by the CNNs."""
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 4.9), dpi=190)
    for ax in axes:
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 2.2)
        ax.axis("off")

    def box(ax, x, y, w, text, color="#e7f0f7", fontsize=9):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, .72, boxstyle="round,pad=0.05,rounding_size=0.06",
            linewidth=.9, edgecolor="#72899a", facecolor=color,
        ))
        ax.text(x + w / 2, y + .36, text, ha="center", va="center", fontsize=fontsize)

    def arrow(ax, x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="->", mutation_scale=10,
            linewidth=1.05, color="#536b7b",
        ))

    # Standard residual block.
    ax = axes[0]
    ax.text(0.05, 1.88, "Residual block của ResidualSmall", fontsize=11, fontweight="bold")
    box(ax, .15, .75, 1.05, "F\n48×H×W", "#f0f3f6")
    box(ax, 1.75, .75, 1.50, "Conv 3×3\n48 sang 48")
    box(ax, 3.80, .75, 1.05, "ReLU", "#eef5e6")
    box(ax, 5.40, .75, 1.50, "Conv 3×3\n48 sang 48")
    box(ax, 8.05, .75, 1.20, "Cộng +", "#fff3dd")
    box(ax, 10.15, .75, 1.55, "F + R(F)\n48×H×W", "#f0f3f6")
    for left, right in ((1.20, 1.75), (3.25, 3.80), (4.85, 5.40), (6.90, 8.05), (9.25, 10.15)):
        arrow(ax, left, 1.11, right, 1.11)
    ax.add_patch(FancyArrowPatch((.67, .72), (8.05, .72), connectionstyle="arc3,rad=.34",
                                 arrowstyle="->", mutation_scale=10, linewidth=1.05,
                                 color="#9a6a35"))
    ax.text(4.30, .15, "đường tắt giữ đặc trưng gốc và hỗ trợ truyền gradient", fontsize=8.4,
            ha="center", color="#76512d")

    # Spatial-attention residual block.
    ax = axes[1]
    ax.text(0.05, 1.91, "Residual block của FaceAttnSR", fontsize=11, fontweight="bold")
    box(ax, .15, .76, .95, "F\n48 kênh", "#f0f3f6")
    box(ax, 1.55, .76, 2.15, "Hai Conv 3×3\nR(F): 48 kênh")
    box(ax, 4.25, 1.25, 1.65, "Conv 3×3\n48 sang 1")
    box(ax, 6.40, 1.25, 1.15, "Sigmoid", "#eef5e6")
    box(ax, 8.05, 1.25, 1.35, "A(F)\n1×H×W", "#eef5e6")
    box(ax, 8.05, .29, 1.35, "Nhân A(F)", "#fff3dd")
    box(ax, 10.10, .29, 1.65, "F + R(F) * A(F)", "#f0f3f6", 8.4)
    arrow(ax, 1.10, 1.12, 1.55, 1.12)
    arrow(ax, 3.70, 1.12, 4.25, 1.61)
    arrow(ax, 5.90, 1.61, 6.40, 1.61)
    arrow(ax, 7.55, 1.61, 8.05, 1.61)
    arrow(ax, 8.72, 1.25, 8.72, 1.01)
    arrow(ax, 3.70, .91, 8.05, .65)
    arrow(ax, 9.40, .65, 10.10, .65)
    ax.add_patch(FancyArrowPatch((.62, .73), (10.10, .46), connectionstyle="arc3,rad=.27",
                                 arrowstyle="->", mutation_scale=10, linewidth=1.05,
                                 color="#9a6a35"))
    ax.text(6.20, .03, "A(F) được broadcast cho cả 48 kênh; mỗi block chỉ thêm 433 tham số",
            fontsize=8.2, ha="center", color="#4f6270")
    fig.tight_layout(h_pad=.4)
    fig.savefig(OUT / "cnn_blocks_detail.png", bbox_inches="tight")
    plt.close(fig)


def swinir_detail() -> None:
    """Show the hierarchy from Swin block to RSTB and x4 reconstruction."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.1), dpi=190)
    for ax in axes:
        ax.set_xlim(0, 14)
        ax.set_ylim(0, 2.25)
        ax.axis("off")

    def box(ax, x, y, w, text, color="#e7f0f7", fontsize=8.6):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, .78, boxstyle="round,pad=0.05,rounding_size=0.06",
            linewidth=.9, edgecolor="#72899a", facecolor=color,
        ))
        ax.text(x + w / 2, y + .39, text, ha="center", va="center", fontsize=fontsize)

    def arrow(ax, x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                     mutation_scale=10, linewidth=1.05, color="#536b7b"))

    ax = axes[0]
    ax.text(.05, 1.95, "Một Swin Transformer block (C = 180)", fontsize=11, fontweight="bold")
    items = [
        (.10, 1.18, "Token\n64×64×180", "#f0f3f6"),
        (1.75, 1.00, "LayerNorm", "#eef5e6"),
        (3.20, 2.20, "W-MSA hoặc SW-MSA\ncửa sổ 8×8, 6 head", "#e6eef8"),
        (5.95, 1.00, "Cộng tắt", "#fff3dd"),
        (7.45, 1.00, "LayerNorm", "#eef5e6"),
        (8.95, 2.05, "MLP + GELU\n180 - 360 - 180", "#eaf4eb"),
        (11.55, 1.00, "Cộng tắt", "#fff3dd"),
        (13.00, .90, "Token ra", "#f0f3f6"),
    ]
    for x, w, text, color in items:
        box(ax, x, .78, w, text, color)
    for x1, x2 in ((1.28, 1.75), (2.75, 3.20), (5.40, 5.95), (6.95, 7.45),
                   (8.45, 8.95), (11.00, 11.55), (12.55, 13.00)):
        arrow(ax, x1, 1.17, x2, 1.17)
    ax.text(4.30, .33, "W-MSA: cửa sổ thường; SW-MSA: dịch cửa sổ 4 pixel ở block kế tiếp",
            ha="center", fontsize=8.2, color="#4f6270")

    ax = axes[1]
    ax.text(.05, 1.96, "Phân cấp của mô hình SwinIR-M x4 dùng trong dự án", fontsize=11, fontweight="bold")
    boxes = [
        (.10, 1.20, "LR RGB\n64×64", "#f0f3f6"),
        (1.72, 1.45, "Conv 3×3\n3 sang 180", "#e7f0f7"),
        (3.62, 2.38, "6 RSTB\nmỗi RSTB: 6 Swin block\n+ Conv 3×3 + residual", "#e6eef8"),
        (6.47, 1.55, "Conv 3×3\n180 sang 180\n+ long skip", "#eaf4eb"),
        (8.48, 1.50, "Conv 3×3\n180 sang 64", "#e7f0f7"),
        (10.42, 1.55, "2 × PixelShuffle2\n64 kênh", "#e7f0f7"),
        (12.43, 1.45, "Conv 3×3\n64 sang RGB", "#e7f0f7"),
    ]
    for x, w, text, color in boxes:
        box(ax, x, .79, w, text, color, 8.2)
    for x1, x2 in ((1.30, 1.72), (3.17, 3.62), (6.00, 6.47), (8.02, 8.48),
                   (9.98, 10.42), (11.97, 12.43)):
        arrow(ax, x1, 1.18, x2, 1.18)
    ax.text(7.00, .27, "Đầu ra học phần hiệu chỉnh Δ; ảnh bicubic x4 được cộng ở cuối",
            ha="center", fontsize=8.4, color="#76512d")
    fig.tight_layout(h_pad=.45)
    fig.savefig(OUT / "swinir_detail.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cc0_example()
    celebahq_test_examples()
    robustness_chart()
    pipeline()
    architecture_overview()
    cnn_blocks_detail()
    swinir_detail()
    print("Saved report figures in", OUT)
