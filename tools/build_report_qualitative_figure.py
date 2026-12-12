"""Build the report figure fig:ch4_qualitative_test (clean Track A, CelebAMask-HQ test split).

Six test images are chosen *before* inference with the same model-independent hash ranking used
by tools/evaluate_phase_e4b.py (sha256 of manifest checksum | seed | image id). Columns:
LR (nearest x4) | Bicubic | ResidualSmall (raw 30k) | FaceAttnSR (raw 30k) | FaceResUNet (EMA 28k)
| SwinIR (EMA 30k, clean) | HR.  Each sample has a second row of zoomed eye / mouth crops.
PSNR (RGB, crop_border=4, data_range=1) is printed under every reconstructed tile.

Output: outputs/report_figures/fig7_qualitative_test.jpg
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from face_sr.data.degrade import bicubic_upsample, load_hr_image, track_a_degrade  # noqa: E402
from face_sr.data.manifest import compute_manifest_checksum, load_manifest  # noqa: E402
from face_sr.inference import select_checkpoint_weights  # noqa: E402
from face_sr.metrics import calculate_psnr  # noqa: E402
from face_sr.models.registry import build_model  # noqa: E402
from tools.evaluate_phase_e4b import choose_visual_ids  # noqa: E402

MANIFEST = ROOT / "data" / "splits" / "manifest.csv"
IMAGES = ROOT / "data" / "CelebAMask-HQ" / "CelebA-HQ-img"
OUT = ROOT / "outputs" / "report_figures" / "fig7_qualitative_test.jpg"

MODELS = [  # (column title, checkpoint, weights mode)
    ("Mạng phần dư\ncỡ nhỏ", ROOT / "runs/final_baseline/best.pt", "raw"),
    ("Mạng phần dư\nchú ý không gian", ROOT / "runs/final_attention/best.pt", "raw"),
    ("Mạng chữ U\nphần dư (EMA)", ROOT / "runs/face_res_unet/best.pt", "ema"),
    ("SwinIR\n(EMA, sạch)", ROOT / "runs/phase_e3_30k/best.pt", "ema"),
]
# zoom boxes on the 256x256 aligned CelebA-HQ face: (top, left, size)
EYE_BOX = (100, 72, 64)
MOUTH_BOX = (164, 96, 64)


def load_model(path: Path, mode: str) -> torch.nn.Module:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"])
    weights, used = select_checkpoint_weights(ckpt, mode)
    model.load_state_dict(weights)
    model.eval()
    print(f"loaded {path.relative_to(ROOT)} weights={used} step={ckpt.get('step')}")
    return model


def to_img(t: torch.Tensor):
    return t.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()


def crop(t: torch.Tensor, box) -> torch.Tensor:
    top, left, size = box
    return t[..., top:top + size, left:left + size]


def zoom_pair(t: torch.Tensor):
    eye = F.interpolate(crop(t, EYE_BOX), size=128, mode="nearest")
    mouth = F.interpolate(crop(t, MOUTH_BOX), size=128, mode="nearest")
    return to_img(torch.cat([eye, mouth], dim=-1))


@torch.no_grad()
def main() -> None:
    rows = load_manifest(MANIFEST)
    test = {str(r.image_id): r for r in rows if r.split == "test"}
    checksum = compute_manifest_checksum(MANIFEST)
    ids = choose_visual_ids(list(test), checksum)
    print("selected test ids:", ids)

    models = [load_model(p, m) for _, p, m in MODELS]
    titles = ["Đầu vào $\\mathbf{x}$\n(64×64, láng giềng)", "Nội suy\nbậc ba"] + [t for t, _, _ in MODELS] + ["Nhãn thực tế\n$\\mathbf{y}$ (256×256)"]

    ncol = len(titles)
    fig = plt.figure(figsize=(ncol * 1.6, len(ids) * 2.45 + 0.55), dpi=220)
    gs = fig.add_gridspec(len(ids) * 2, ncol, height_ratios=[2, 1] * len(ids), hspace=0.08, wspace=0.04,
                          left=0.022, right=0.995, top=1 - 0.55 / (len(ids) * 2.45 + 0.55), bottom=0.012)

    for r, image_id in enumerate(ids):
        hr = load_hr_image(str(IMAGES / test[image_id].relative_hr_path), target_size=256).unsqueeze(0)
        lr = track_a_degrade(hr)
        lr_near = F.interpolate(lr, size=256, mode="nearest")
        bic = bicubic_upsample(lr).clamp(0, 1)
        outs = [m(lr).clamp(0, 1) for m in models]
        panels = [lr_near, bic] + outs + [hr]
        psnrs = [None] + [calculate_psnr(p, hr, crop_border=4, data_range=1.0)[0] for p in [bic] + outs] + [None]
        for c, (img, ps) in enumerate(zip(panels, psnrs)):
            ax = fig.add_subplot(gs[2 * r, c])
            ax.imshow(to_img(img))
            ax.set_xticks([]); ax.set_yticks([])
            if c > 0 and c < ncol:
                for (top, left, size), col in ((EYE_BOX, "#00c8ff"), (MOUTH_BOX, "#ffb000")):
                    ax.add_patch(plt.Rectangle((left, top), size, size, fill=False, lw=0.8, ec=col))
            if r == 0:
                ax.set_title(titles[c], fontsize=6.3, pad=3)
            if ps is not None:
                val = float(ps)
                ax.text(0.98, 0.02, f"{val:.2f} dB".replace(".", ","), transform=ax.transAxes, ha="right",
                        va="bottom", fontsize=5.2, color="white",
                        bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.6))
            if c == 0:
                ax.set_ylabel(f"#{image_id}", fontsize=5.5, labelpad=1)
            axz = fig.add_subplot(gs[2 * r + 1, c])
            axz.imshow(zoom_pair(img))
            axz.set_xticks([]); axz.set_yticks([])
            for s in axz.spines.values():
                s.set_linewidth(0.4)
            print(f"  id={image_id} col={c} psnr={'' if ps is None else round(float(ps), 4)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, pil_kwargs={"quality": 90})
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
