"""Build a labeled, local-only 25-face gallery from frozen native LR crops."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo.phase_e_app import PhaseE4DemoEngine


MEDIUM_64_IDS = (
    "real_20", "real_21", "real_22", "real_24", "real_25",
    "real_26", "real_27", "real_28", "real_29", "real_30",
)
PANELS = ("LR nearest", "Bicubic", "ResidualSmall", "E3 EMA", "Fine-tune 5k EMA")


def load_items() -> list[tuple[dict, Path, int]]:
    sources = (
        (Path("tools/real_lr_e4c_manifest.json"), Path("runs/real_lr_e4c/crops"), 64),
        (Path("runs/real_lr_e4c/native128_practical/manifest.json"),
         Path("runs/real_lr_e4c/native128_practical/crops"), 128),
        (Path("tools/real_lr_native128_extra_manifest.json"),
         Path("runs/real_lr_e4c/native128_extra/crops"), 128),
    )
    chosen = []
    for manifest_path, crops_dir, size in sources:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        items = manifest.get("items", manifest.get("samples", []))
        if size == 64:
            items_by_id = {item["id"]: item for item in items}
            items = [items_by_id[image_id] for image_id in MEDIUM_64_IDS]
            if any(item.get("tier") != "medium" for item in items):
                raise ValueError("The 64×64 gallery must use the frozen medium tier.")
        for item in items:
            chosen.append((item, crops_dir / f"{item['id']}.png", size))
    if len(chosen) != 25 or len({item["id"] for item, _, _ in chosen}) != 25:
        raise ValueError("Expected 25 distinct native LR crops.")
    return chosen


def make_page(rows: list[tuple[str, tuple]], size: int) -> Image.Image:
    header = 24
    page = Image.new("RGB", (size * len(PANELS), (size + header) * len(rows)), "white")
    draw = ImageDraw.Draw(page)
    for row_index, (image_id, outputs) in enumerate(rows):
        top = row_index * (size + header)
        for col, (label, panel) in enumerate(zip(PANELS, outputs[:5])):
            x = col * size
            draw.text((x + 4, top + 4), f"{image_id} | {label}", fill="black")
            if panel.size != (size, size):
                panel = panel.resize((size, size), Image.Resampling.NEAREST)
            page.paste(panel, (x, top + header))
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/final_real_lr_gallery"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.device == "cpu" or (args.device is None and not torch.cuda.is_available()):
        torch.set_num_threads(min(4, torch.get_num_threads()))
    engine = PhaseE4DemoEngine(
        "runs/final_baseline/best.pt",
        "runs/phase_e3_30k/best.pt",
        device=torch.device(args.device) if args.device else None,
        finetune_checkpoint="runs/phase_e4_finetune_5k/checkpoint_step_5000.pt",
    )
    chosen = load_items()
    groups = {64: [], 128: []}
    provenance = []
    for item, path, size in chosen:
        if not path.is_file():
            raise FileNotFoundError(f"Missing native LR crop: {path}")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        if rgb.size != (size, size):
            raise ValueError(f"Unexpected size for {item['id']}: {rgb.size}")
        pixel_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        if pixel_sha != item["crop_rgb_sha256"]:
            raise ValueError(f"Pixel SHA-256 mismatch for {item['id']}")
        start = time.perf_counter()
        outputs = engine.process_image(rgb)
        if outputs[5] is not None or "không thể tính PSNR" not in outputs[6]:
            raise AssertionError("Native LR has no HR reference or PSNR value.")
        groups[size].append((item["id"], outputs))
        provenance.append({
            "id": item["id"], "input_size": size,
            "source_sha256": item["source_sha256"],
            "crop_rgb_sha256": pixel_sha,
            "inference_seconds": round(time.perf_counter() - start, 3),
        })
        print(f"{item['id']}: {size}×{size} -> {size * 4}×{size * 4}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    page_paths = []
    for size, rows in groups.items():
        for page_index in range(0, len(rows), 5):
            page = make_page(rows[page_index:page_index + 5], size * 4)
            path = args.out_dir / f"native{size}_page_{page_index // 5 + 1}.png"
            page.save(path)
            page_paths.append(str(path))
    summary = {
        "purpose": "Labeled internal gallery; selected by existing manifests and face-size tier, without model output ranking",
        "sample_count": len(chosen),
        "source_scene_count": len({item["source_sha256"] for item, _, _ in chosen}),
        "model_checkpoints": {
            "e3_ema_sha256": engine.swinir_sha256,
            "finetune_5k_ema_sha256": engine.finetune_sha256,
        },
        "paired_hr_available": False,
        "psnr_computed": False,
        "license_note": "WIDER FACE mirror assets: internal noncommercial evaluation; do not publish modified images",
        "pages": page_paths,
        "items": provenance,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(page_paths)} pages and summary to {args.out_dir}")


if __name__ == "__main__":
    main()
