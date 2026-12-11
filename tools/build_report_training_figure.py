"""Build the report figure fig:ch4_training_curves from runs/face_res_unet/train_metrics.jsonl.

(a) train L1 loss (logged every 100 steps), (b) warmup + cosine learning rate,
(c) validation PSNR on 2,993 images (every 1,000 steps) for raw vs EMA weights, with the bicubic
val baseline (28.4233 dB, Table tab:ch4_main_test_results) as reference.

Output: outputs/report_figures/fig6_training_curves.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "runs" / "face_res_unet" / "train_metrics.jsonl"
OUT = ROOT / "outputs" / "report_figures" / "fig6_training_curves.pdf"
BICUBIC_VAL_PSNR = 28.4233


def vn(x: float, nd: int) -> str:
    """Vietnamese number format: '.' thousands, ',' decimals."""
    s = f"{x:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def main() -> None:
    train, val = [], []
    for line in LOG.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if "val_psnr_raw" in d:
            val.append(d)
        elif d.get("event") == "train":
            train.append(d)

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), constrained_layout=True)
    step_fmt = FuncFormatter(lambda x, _: vn(x, 0))

    ax = axes[0]
    ax.plot([d["step"] for d in train], [d["train_loss"] for d in train], lw=0.9, color="#1f77b4")
    ax.set_title("(a) Hàm mất mát $\\mathcal{L}_1$ trên tập huấn luyện")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: vn(y, 4)))

    ax = axes[1]
    ax.plot([d["step"] for d in train], [d["learning_rate"] for d in train], lw=1.2, color="#2ca02c")
    ax.set_title("(b) Tốc độ học $\\eta_t$ (khởi động + cô-sin)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: vn(y * 1e4, 1)))
    ax.set_ylabel("$\\eta_t$ ($\\times 10^{-4}$)")

    ax = axes[2]
    steps = [d["step"] for d in val]
    ax.plot(steps, [d["val_psnr_raw"] for d in val], "-o", ms=2.5, lw=1.1, label="$\\theta^{(t)}$ (trực tuyến)")
    ax.plot(steps, [d["val_psnr_ema"] for d in val], "-s", ms=2.5, lw=1.1, label="$\\theta_{\\mathrm{EMA}}^{(t)}$")
    ax.axhline(BICUBIC_VAL_PSNR, ls="--", lw=1, color="gray", label="Nội suy bậc ba")
    ax.set_title("(c) PSNR kiểm định (2.993 ảnh)")
    ax.set_ylabel("PSNR (dB)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: vn(y, 1)))
    ax.legend(loc="lower right", fontsize=8)

    for ax in axes:
        ax.set_xlabel("Bước cập nhật $t$")
        ax.xaxis.set_major_formatter(step_fmt)
        ax.set_xlim(0, 30500)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    first, last = train[0], train[-5000 // 100:]
    print("loss@", first["step"], first["train_loss"], "last-5k range", min(d["train_loss"] for d in last), max(d["train_loss"] for d in last))
    print("val points", len(val), "best EMA", max(d["val_psnr_ema"] for d in val))
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
