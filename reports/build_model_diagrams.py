"""Draw the three inference architectures used in the report."""

from pathlib import Path

from matplotlib import use

use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent / "images"
WIDTH = 456
INK = "#17293b"
MUTED = "#47596a"
LINE = "#bcc9d4"


def _canvas(height, model, mechanism):
    fig = plt.figure(figsize=(WIDTH / 72, height / 72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(0, height))
    ax.set_axis_off()
    ax.text(8, height - 14, model, color=INK, fontsize=13, weight="bold", va="center")
    ax.text(448, height - 14, mechanism, color=MUTED, fontsize=8.5, ha="right", va="center")
    ax.plot([8, 448], [height - 27] * 2, color=LINE, linewidth=0.7)
    return fig, ax


def _node(ax, x, y, width, height, title, details=(), *, accent=LINE, fill="#ffffff"):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0,rounding_size=4",
        facecolor=fill, edgecolor=accent, linewidth=0.9,
    ))
    center_x = x + width / 2
    title_y = y + height / 2 + 5.75 * len(details)
    ax.text(center_x, title_y, title, ha="center", va="center",
            color=INK, fontsize=9, weight="bold")
    for index, detail in enumerate(details, 1):
        ax.text(center_x, title_y - 11.5 * index, detail, ha="center", va="center",
                color=MUTED, fontsize=8.2)


def _flow(ax, *points, color=MUTED, dashed=False):
    # Draw orthogonal segments with one arrowhead at the destination.
    linestyle = (0, (3, 2)) if dashed else "-"
    if len(points) > 2:
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, color=color, linewidth=1, linestyle=linestyle, zorder=2)
    ax.add_patch(FancyArrowPatch(
        points[-2], points[-1], arrowstyle="-|>", mutation_scale=8,
        shrinkA=0, shrinkB=0.6, linewidth=1, color=color, linestyle=linestyle, zorder=2,
    ))


def _sparnet():
    blue, pale = "#245c8b", "#edf5fb"
    fig, ax = _canvas(218, "SPARNet-x4", "Chú ý không gian trong khối dư")
    _node(ax, 8, 135, 53, 43, "Ảnh LR", ("128 × 128",))
    _node(ax, 75, 135, 81, 43, "Mã hóa", ("Conv + 3 FAU", "128 → 16"),
          accent=blue, fill=pale)
    _node(ax, 170, 135, 78, 43, "Thân mạng", ("10 FAU", "128 kênh ở 16²"),
          accent=blue, fill=pale)
    _node(ax, 262, 135, 86, 43, "Giải mã", ("5 FAU tăng mẫu", "16 → 512"),
          accent=blue, fill=pale)
    _node(ax, 362, 135, 86, 43, "Ảnh SR", ("Conv 3×3", "512 × 512"))
    for left, right in ((61, 75), (156, 170), (248, 262), (348, 362)):
        _flow(ax, (left, 156.5), (right, 156.5))

    ax.text(8, 119, "Bên trong một khối chú ý khuôn mặt (FAU)",
            color=INK, fontsize=9, weight="bold", va="center")
    ax.add_patch(FancyBboxPatch(
        (8, 8), 440, 99, boxstyle="round,pad=0,rounding_size=5",
        facecolor="#f8fbfe", edgecolor=LINE, linewidth=0.8,
    ))
    _node(ax, 57, 44, 96, 28, "Nhánh tích chập")
    _node(ax, 181, 17, 117, 22, "Hourglass + sigmoid", accent=blue, fill=pale)
    ax.text(187, 93, "Đường tắt", ha="center", va="center", color=MUTED, fontsize=8.2)
    _flow(ax, (25, 58), (57, 58))
    _flow(ax, (33, 58), (33, 84), (365, 84), (365, 67))
    _flow(ax, (153, 58), (310, 58))
    _flow(ax, (165, 58), (165, 28), (181, 28), color=blue)
    _flow(ax, (298, 28), (319, 28), (319, 49), color=blue)
    _flow(ax, (328, 58), (356, 58))
    _flow(ax, (374, 58), (431, 58))
    for x in (33, 165):
        ax.add_patch(Circle((x, 58), 1.6, color=MUTED, zorder=3))
    for x, operator in ((319, "×"), (365, "+")):
        ax.add_patch(Circle((x, 58), 9, facecolor="white", edgecolor=blue, zorder=3))
        ax.text(x, 58, operator, ha="center", va="center", color=blue, fontsize=11, zorder=4)
    ax.text(237, 65, "Đặc trưng", ha="center", color=MUTED, fontsize=8.2)
    ax.text(328, 28, "Mặt nạ chú ý", va="center", color=blue, fontsize=8.2)
    return fig


def _hifacegan():
    amber, pale = "#95520e", "#fdf3e5"
    fig, ax = _canvas(170, "HiFaceGAN-x4", "Đặc trưng nhiều tỷ lệ điều biến SPADE")
    _node(ax, 8, 80, 52, 47, "Ảnh LR", ("128 × 128",))
    _node(ax, 74, 80, 68, 47, "Bicubic", ("512 × 512",))
    _node(ax, 161, 80, 91, 47, "Hạ mẫu + Conv", ("768 kênh ở 16²",),
          accent=amber, fill=pale)
    _node(ax, 268, 80, 101, 47, "Giải mã SPADE", ("5 lần tăng mẫu", "16 → 512"),
          accent=amber, fill=pale)
    _node(ax, 385, 80, 63, 47, "Ảnh SR", ("Conv + tanh", "512 × 512"))
    for left, right in ((60, 74), (142, 161), (252, 268), (369, 385)):
        _flow(ax, (left, 103.5), (right, 103.5))

    _node(ax, 161, 10, 117, 47, "Bộ mã hóa CAS", ("6 mức đặc trưng", "512 → 16 · dùng LIP"),
          accent=amber, fill=pale)
    _flow(ax, (150, 103.5), (150, 33.5), (161, 33.5))
    ax.add_patch(Circle((150, 103.5), 1.6, color=MUTED, zorder=3))
    _flow(ax, (278, 33.5), (318, 33.5), (318, 80), color=amber, dashed=True)
    ax.text(326, 54, "Điều kiện theo từng tỷ lệ", color=amber, fontsize=8.2, va="center")
    return fig


def _psfrgan():
    green, pale = "#1c6b55", "#edf7f2"
    fig, ax = _canvas(220, "PSFRGAN-x4", "Bộ sinh được điều biến bằng mặt nạ")
    _node(ax, 8, 110, 59, 43, "Ảnh LR", ("128 × 128",))
    _node(ax, 91, 142, 84, 38, "ParseNet", ("Đóng băng",), accent=green, fill=pale)
    _node(ax, 196, 142, 105, 38, "Mặt nạ dự đoán", ("19 kênh one-hot",),
          accent=green, fill=pale)
    _node(ax, 91, 84, 84, 38, "Bicubic", ("RGB · 512 × 512",))
    _node(ax, 244, 84, 161, 38, "Ghép theo kênh", ("3 RGB + 19 nhãn = 22 kênh",),
          accent=green, fill=pale)
    _flow(ax, (67, 131.5), (77, 131.5), (77, 161), (91, 161))
    _flow(ax, (77, 131.5), (77, 103), (91, 103))
    ax.add_patch(Circle((77, 131.5), 1.6, color=MUTED, zorder=3))
    _flow(ax, (175, 161), (196, 161))
    _flow(ax, (265, 142), (265, 122))
    _flow(ax, (175, 103), (244, 103))

    _node(ax, 8, 8, 119, 45, "Hằng số học được", ("1.024 kênh ở 16²",))
    _node(ax, 148, 8, 191, 45, "PSFRGenerator", ("1 khối đầu + 5 lần tăng mẫu", "16 → 512"),
          accent=green, fill=pale)
    _node(ax, 362, 8, 86, 45, "Ảnh SR", ("Conv 3×3", "512 × 512"))
    _flow(ax, (127, 30.5), (148, 30.5))
    _flow(ax, (339, 30.5), (362, 30.5))
    _flow(ax, (290, 84), (290, 53), color=green, dashed=True)
    ax.text(298, 69, "Điều biến qua SPADE", color=green, fontsize=8.2, va="center")
    return fig


def build_ch2_model_diagrams() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, draw in (("sparnet", _sparnet), ("hifacegan", _hifacegan), ("psfrgan", _psfrgan)):
        fig = draw()
        fig.savefig(OUT_DIR / f"ch2_{name}_arch.png", dpi=360)
        plt.close(fig)


if __name__ == "__main__":
    build_ch2_model_diagrams()
