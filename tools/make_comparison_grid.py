"""Generate fixed 6-panel qualitative comparison images across all methods."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


TILE_SIZE = 512
GAP = 8
PADDING = 16
TOP_BAR_HEIGHT = 48
LABEL_BAR_HEIGHT = 54


def _load_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    ids = payload["ids"] if isinstance(payload, dict) else payload
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Expected non-empty unique IDs in {path}")
    return list(ids)


def _load_metrics(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["id"]: row for row in csv.DictReader(stream)}


def _format_metrics(row: dict[str, str] | None) -> str:
    if not row:
        return ""
    psnr = float(row["psnr_rgb"])
    ssim = float(row["ssim_rgb"])
    if "lpips" in row:
        lpips_val = float(row["lpips"])
        return f"PSNR {psnr:.2f} | SSIM {ssim:.3f} | LPIPS {lpips_val:.3f}"
    return f"PSNR {psnr:.2f} | SSIM {ssim:.3f}"


def _open_rgb_512(path: Path) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(f"Missing image for comparison grid: {path}")
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    if image.size != (TILE_SIZE, TILE_SIZE):
        raise ValueError(f"Expected {TILE_SIZE}x{TILE_SIZE} image at {path}, got {image.size}")
    return image


def build_comparisons(
    *,
    pairs: Path,
    split: str,
    ids_path: Path,
    sample_dirs: dict[str, Path],
    output_dir: Path,
    metric_csvs: dict[str, Path] | None = None,
) -> list[dict]:
    selected_ids = _load_ids(ids_path)
    with (pairs / "pairs.csv").open(newline="", encoding="utf-8") as stream:
        pair_rows = {
            f'{row["source"]}:{row["image_id"]}': row
            for row in csv.DictReader(stream)
            if row["split"] == split
        }
    metrics_by_method = {
        name: _load_metrics(path) for name, path in (metric_csvs or {}).items()
    }

    columns = (
        ("lr_bicubic", "LR (128->512 Bicubic)"),
        ("bicubic", "Bicubic"),
        ("sparnet", "SPARNet (25k)"),
        ("hifacegan", "HiFaceGAN (10k)"),
        ("psfrgan", "PSFRGAN (10k)"),
        ("hr", "HR (Ground Truth)"),
    )
    width = PADDING * 2 + len(columns) * TILE_SIZE + (len(columns) - 1) * GAP
    height = PADDING * 2 + TOP_BAR_HEIGHT + LABEL_BAR_HEIGHT + TILE_SIZE
    title_font = ImageFont.load_default(size=24)
    col_font = ImageFont.load_default(size=20)
    sub_font = ImageFont.load_default(size=15)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for index, image_id in enumerate(selected_ids, start=1):
        row = pair_rows.get(image_id)
        if row is None:
            raise ValueError(f"ID {image_id} not found in {split} split of {pairs}")
        stem = image_id.replace(":", "__")
        with Image.open(pairs / row["lr_path"]) as opened:
            lr_upscaled = opened.convert("RGB").resize(
                (TILE_SIZE, TILE_SIZE), Image.Resampling.BICUBIC
            )
        hr_image = _open_rgb_512(pairs / row["hr_path"])
        panels = {
            "lr_bicubic": lr_upscaled,
            "bicubic": _open_rgb_512(sample_dirs["bicubic"] / f"{stem}.png"),
            "sparnet": _open_rgb_512(sample_dirs["sparnet"] / f"{stem}.png"),
            "hifacegan": _open_rgb_512(sample_dirs["hifacegan"] / f"{stem}.png"),
            "psfrgan": _open_rgb_512(sample_dirs["psfrgan"] / f"{stem}.png"),
            "hr": hr_image,
        }

        canvas = Image.new("RGB", (width, height), (248, 249, 251))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (PADDING, PADDING + 6),
            f"[{index:02d}/{len(selected_ids):02d}] ID: {image_id}  (Split: {split}, 128x128 -> 512x512)",
            fill=(20, 24, 31),
            font=title_font,
        )

        y_label = PADDING + TOP_BAR_HEIGHT
        y_img = y_label + LABEL_BAR_HEIGHT
        entry_metrics = {}
        for col_idx, (key, label) in enumerate(columns):
            x = PADDING + col_idx * (TILE_SIZE + GAP)
            draw.text((x + 4, y_label), label, fill=(25, 30, 38), font=col_font)
            sub_text = _format_metrics(metrics_by_method.get(key, {}).get(image_id))
            if sub_text:
                draw.text((x + 4, y_label + 26), sub_text, fill=(75, 85, 99), font=sub_font)
                entry_metrics[key] = metrics_by_method[key][image_id]
            canvas.paste(panels[key], (x, y_img))

        filename = f"{index:02d}_{stem}.png"
        out_path = output_dir / filename
        canvas.save(out_path, format="PNG")
        manifest.append({"index": index, "id": image_id, "file": filename, "metrics": entry_metrics})

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--bicubic-dir", type=Path, required=True)
    parser.add_argument("--sparnet-dir", type=Path, required=True)
    parser.add_argument("--hifacegan-dir", type=Path, required=True)
    parser.add_argument("--psfrgan-dir", type=Path, required=True)
    parser.add_argument("--bicubic-csv", type=Path)
    parser.add_argument("--sparnet-csv", type=Path)
    parser.add_argument("--hifacegan-csv", type=Path)
    parser.add_argument("--psfrgan-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest = build_comparisons(
        pairs=args.pairs,
        split=args.split,
        ids_path=args.ids,
        sample_dirs={
            "bicubic": args.bicubic_dir,
            "sparnet": args.sparnet_dir,
            "hifacegan": args.hifacegan_dir,
            "psfrgan": args.psfrgan_dir,
        },
        metric_csvs={
            k: v
            for k, v in (
                ("bicubic", args.bicubic_csv),
                ("sparnet", args.sparnet_csv),
                ("hifacegan", args.hifacegan_csv),
                ("psfrgan", args.psfrgan_csv),
            )
            if v is not None
        },
        output_dir=args.output_dir,
    )
    print(json.dumps({"count": len(manifest), "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
