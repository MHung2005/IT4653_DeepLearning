"""Run frozen models on real LR crops and prepare a small blind visual review."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time

from PIL import Image, ImageDraw

from tools.prepare_real_lr_e4c import sha256_file


METHODS = (
    "bicubic",
    "residual_small",
    "face_swinir_ema",
    "real_esrgan_x4plus",
    "gfpgan_v13_unaligned",
)


def load_items(manifest_path: Path, root: Path) -> list[dict]:
    items = json.loads(manifest_path.read_text())["items"]
    if len(items) != 30 or len({item["id"] for item in items}) != 30:
        raise ValueError("Expected 30 unique, frozen real-LR samples")
    for item in items:
        crop = root / "crops" / f"{item['id']}.png"
        with Image.open(crop) as image:
            if image.size != (64, 64):
                raise ValueError(f"Expected native 64×64 LR crop: {crop}")
            if hashlib.sha256(image.convert("RGB").tobytes()).hexdigest() != item["crop_rgb_sha256"]:
                raise ValueError(f"Native LR pixel checksum mismatch: {crop}")
    return items


def project(items: list[dict], root: Path, threads: int) -> None:
    import torch

    from demo.phase_e_app import PhaseE4DemoEngine

    torch.set_num_threads(threads)
    engine = PhaseE4DemoEngine(
        "runs/final_baseline/best.pt",
        "runs/phase_e3_30k/best.pt",
        device=torch.device("cpu"),
    )
    times = []
    for item in items:
        sample_dir = root / "outputs" / item["id"]
        sample_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(root / "crops" / f"{item['id']}.png") as image:
            start = time.perf_counter()
            lr_preview, bicubic, residual, swinir, hr, _ = engine.process_image(image)
            times.append(time.perf_counter() - start)
        if hr is not None:
            raise RuntimeError("Real LR must have no HR reference or PSNR")
        for name, result in (
            ("lr_nearest", lr_preview),
            ("bicubic", bicubic),
            ("residual_small", residual),
            ("face_swinir_ema", swinir),
        ):
            if result.size != (256, 256):
                raise ValueError(f"Wrong output shape: {item['id']} {name}")
            result.save(sample_dir / f"{name}.png")
    report = {
        "samples": len(items),
        "checkpoint_swinir_sha256": engine.swinir_sha256,
        "checkpoint_swinir_step": engine.swinir_step,
        "device": "cpu",
        "threads": threads,
        "total_seconds": round(sum(times), 3),
        "mean_seconds_per_crop": round(sum(times) / len(times), 3),
        "hr_reference": False,
        "psnr_computed": False,
    }
    (root / "project_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def references(items: list[dict], root: Path, threads: int) -> None:
    """Run direct x4 Real-ESRGAN and an exploratory unaligned GFPGAN probe."""
    import cv2
    import numpy as np
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.utils import img2tensor, tensor2img
    from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean
    from torchvision.transforms.functional import normalize

    torch.set_num_threads(threads)
    esr_path = root / "models" / "RealESRGAN_x4plus.pth"
    gfp_path = root / "models" / "GFPGANv1.3.pth"
    esr = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    esr.load_state_dict(torch.load(esr_path, map_location="cpu")["params_ema"], strict=True)
    esr.eval()
    gfp = GFPGANv1Clean(
        out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
        fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True,
        narrow=1, sft_half=True,
    )
    gfp.load_state_dict(torch.load(gfp_path, map_location="cpu")["params_ema"], strict=True)
    gfp.eval()
    times = {"real_esrgan_x4plus": [], "gfpgan_v13_unaligned": []}
    for item in items:
        sample_dir = root / "outputs" / item["id"]
        sample_dir.mkdir(parents=True, exist_ok=True)
        rgb = np.asarray(Image.open(root / "crops" / f"{item['id']}.png").convert("RGB"))
        x = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
        start = time.perf_counter()
        with torch.inference_mode():
            esr_out = esr(x).squeeze(0).clamp(0, 1)
        times["real_esrgan_x4plus"].append(time.perf_counter() - start)
        esr_img = Image.fromarray((esr_out.permute(1, 2, 0).numpy() * 255).round().astype("uint8"))
        esr_img.save(sample_dir / "real_esrgan_x4plus.png")

        # Official GFPGAN aligned-face path resizes to 512; these crops are centered
        # but not landmark aligned, so this is an exploratory input-domain probe.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        aligned_input = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
        tensor = img2tensor(aligned_input / 255.0, bgr2rgb=True, float32=True)
        normalize(tensor, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        start = time.perf_counter()
        with torch.inference_mode():
            restored = gfp(tensor.unsqueeze(0), return_rgb=False, weight=0.5)[0]
        times["gfpgan_v13_unaligned"].append(time.perf_counter() - start)
        out_bgr = tensor2img(restored.squeeze(0), rgb2bgr=True, min_max=(-1, 1))
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(out_rgb).resize((256, 256), Image.Resampling.LANCZOS).save(
            sample_dir / "gfpgan_v13_unaligned.png"
        )
    report = {
        "samples": len(items), "device": "cpu", "threads": threads,
        "real_esrgan_sha256": sha256_file(esr_path),
        "gfpgan_sha256": sha256_file(gfp_path),
        "mean_seconds_per_crop": {
            name: round(sum(values) / len(values), 3) for name, values in times.items()
        },
        "gfpgan_protocol": "Native 64 LR resized to 512, treated as aligned, then 512 output resized to 256. Crop was not landmark aligned; exploratory only.",
        "hr_reference": False, "psnr_computed": False,
    }
    (root / "references_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def blind(items: list[dict], root: Path) -> None:
    review_dir = root / "blind_review"
    review_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    orders = []
    for _ in range(len(items) // len(METHODS)):
        base = list(METHODS)
        rng.shuffle(base)
        rotations = list(range(len(METHODS)))
        rng.shuffle(rotations)
        orders.extend(base[offset:] + base[:offset] for offset in rotations)
    with (root / "answer_key.csv").open("w", newline="") as key_file, (
        review_dir / "ratings_template.csv"
    ).open("w", newline="") as rating_file:
        key_writer = csv.writer(key_file)
        key_writer.writerow(["sample_id", "panel", "method"])
        rating_writer = csv.writer(rating_file)
        rating_writer.writerow([
            "sample_id", "reviewer_id", "clearest_panel_A-E", "most_faithful_panel_A-E",
            "least_artifacts_panel_A-E", "notes",
        ])
        for item, order in zip(items, orders):
            sample_dir = root / "outputs" / item["id"]
            panels = ["lr_nearest"] + order
            canvas = Image.new("RGB", (256 * len(panels), 284), "white")
            draw = ImageDraw.Draw(canvas)
            for col, method in enumerate(panels):
                path = sample_dir / f"{method}.png"
                with Image.open(path) as image:
                    if image.size != (256, 256):
                        raise ValueError(f"Wrong blind review panel size: {path}")
                    canvas.paste(image.convert("RGB"), (col * 256, 28))
                label = "LR INPUT" if col == 0 else chr(ord("A") + col - 1)
                draw.text((col * 256 + 8, 8), label, fill="black")
                if col:
                    key_writer.writerow([item["id"], label, method])
            canvas.save(review_dir / f"{item['id']}.png")
            rating_writer.writerow([item["id"], "", "", "", "", ""])
    print(f"Prepared {len(items)} blind grids in {review_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("project", "references", "blind"))
    parser.add_argument("--manifest", type=Path, default=Path("tools/real_lr_e4c_manifest.json"))
    parser.add_argument("--root", type=Path, default=Path("runs/real_lr_e4c"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    items = load_items(args.manifest, args.root)
    if args.mode == "project":
        project(items, args.root, args.threads)
    elif args.mode == "references":
        references(items, args.root, args.threads)
    else:
        blind(items, args.root)


if __name__ == "__main__":
    main()
