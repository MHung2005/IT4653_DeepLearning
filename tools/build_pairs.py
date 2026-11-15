"""Build reproducible 128x128 LR / 512x512 HR face pairs from a frozen manifest."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps, __version__ as pillow_version


FIELDS = (
    "source",
    "image_id",
    "split",
    "hr_path",
    "lr_path",
    "source_sha256",
    "hr_sha256",
    "lr_sha256",
)
RECIPE_VERSION = 1
HR_SIZE = 512
LR_SIZE = 128


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(manifest: Path, sources: Path, benchmark: Path | None = None):
    manifest_sha = sha256_file(manifest)
    metadata = json.loads(sources.read_text(encoding="utf-8"))
    if metadata["combined_manifest_sha256"] != manifest_sha:
        raise ValueError("Manifest checksum differs from sources.json")
    roots = {name: Path(path) for name, path in metadata["roots"].items()}
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {
            "source", "image_id", "split", "relative_hr_path"
        }.issubset(reader.fieldnames):
            raise ValueError("Manifest is missing required columns")
        rows = list(reader)
    keys = [f'{row["source"]}:{row["image_id"]}' for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate source/image_id in manifest")
    selected_ids = None
    if benchmark is not None:
        frozen = json.loads(benchmark.read_text(encoding="utf-8"))
        if frozen["manifest_sha256"] != manifest_sha:
            raise ValueError("Benchmark was frozen against a different manifest")
        selected_ids = frozen["ids"]
        if len(selected_ids) != frozen["count"] or len(selected_ids) != len(set(selected_ids)):
            raise ValueError("Invalid benchmark ID list")
        by_key = dict(zip(keys, rows))
        if set(selected_ids) - set(by_key):
            raise ValueError("Benchmark contains IDs absent from manifest")
        rows = [by_key[key] for key in selected_ids]
        if any(row["split"] != frozen["split"] for row in rows):
            raise ValueError("Benchmark IDs have the wrong split")
    for row in rows:
        if row["source"] not in roots:
            raise ValueError(f'Unknown source: {row["source"]}')
        relative = Path(row["relative_hr_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe image path: {relative}")
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError(f'Invalid split: {row["split"]}')
    return rows, roots, manifest_sha, selected_ids


def _save_png(image: Image.Image, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    image.save(temporary, format="PNG", compress_level=4)
    temporary.replace(destination)


def _build_one(task: tuple[dict, str, str, dict | None]) -> dict[str, str]:
    row, root, output_dir, previous = task
    source = Path(root) / row["relative_hr_path"]
    if not source.is_file():
        raise FileNotFoundError(source)
    stem = f'{row["source"]}__{row["image_id"]}'
    hr_relative = Path(row["split"]) / "hr" / f"{stem}.png"
    lr_relative = Path(row["split"]) / "lr" / f"{stem}.png"
    hr_path = Path(output_dir) / hr_relative
    lr_path = Path(output_dir) / lr_relative
    source_hash = sha256_file(source)
    previous_valid = bool(previous and previous["source_sha256"] == source_hash and
                          previous["hr_path"] == hr_relative.as_posix() and
                          previous["lr_path"] == lr_relative.as_posix() and
                          hr_path.is_file() and lr_path.is_file() and
                          previous["hr_sha256"] == sha256_file(hr_path) and
                          previous["lr_sha256"] == sha256_file(lr_path))
    if not previous_valid:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        if image.width < HR_SIZE or image.height < HR_SIZE or image.width != image.height:
            raise ValueError(f"Expected square source at least {HR_SIZE}px: {source}")
        hr = image.resize((HR_SIZE, HR_SIZE), Image.Resampling.BICUBIC)
        lr = hr.resize((LR_SIZE, LR_SIZE), Image.Resampling.BICUBIC)
        _save_png(hr, hr_path)
        _save_png(lr, lr_path)
    with Image.open(hr_path) as hr, Image.open(lr_path) as lr:
        if hr.size != (HR_SIZE, HR_SIZE) or lr.size != (LR_SIZE, LR_SIZE):
            raise ValueError(f"Pair has wrong dimensions: {stem}")
    return {
        "source": row["source"],
        "image_id": row["image_id"],
        "split": row["split"],
        "hr_path": hr_relative.as_posix(),
        "lr_path": lr_relative.as_posix(),
        "source_sha256": source_hash,
        "hr_sha256": sha256_file(hr_path),
        "lr_sha256": sha256_file(lr_path),
    }


def build_pairs(
    manifest: Path,
    sources: Path,
    output_dir: Path,
    benchmark: Path | None = None,
    workers: int = 1,
    source_roots: list[str] | None = None,
) -> dict:
    if workers < 1:
        raise ValueError("workers must be positive")
    rows, roots, manifest_sha, selected_ids = read_manifest(manifest, sources, benchmark)
    for override in source_roots or []:
        name, separator, path = override.partition("=")
        if not separator or name not in roots or not path:
            raise ValueError(f"Expected known_source=/absolute/path: {override}")
        roots[name] = Path(path)
    recipe = {
        "recipe_version": RECIPE_VERSION,
        "manifest_sha256": manifest_sha,
        "selection": "all" if selected_ids is None else "benchmark",
        "selected_ids_sha256": None if selected_ids is None else hashlib.sha256(
            "\n".join(selected_ids).encode("utf-8")
        ).hexdigest(),
        "hr_size": HR_SIZE,
        "lr_size": LR_SIZE,
        "resize": "Pillow BICUBIC; source to HR, then HR to LR",
        "pillow_version": pillow_version,
        "format": "RGB PNG",
        "count": len(rows),
    }
    recipe_path = output_dir / "recipe.json"
    if recipe_path.exists():
        if json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
            raise ValueError("Output directory belongs to a different pair recipe")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"Nonempty output directory has no recipe: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    manifest_out = output_dir / "pairs.csv"
    previous_rows = {}
    if manifest_out.is_file():
        with manifest_out.open(newline="", encoding="utf-8") as stream:
            previous_rows = {f'{r["source"]}:{r["image_id"]}': r for r in csv.DictReader(stream)}
    tasks = ((row, str(roots[row["source"]]), str(output_dir),
              previous_rows.get(f'{row["source"]}:{row["image_id"]}')) for row in rows)
    if workers == 1:
        completed = [_build_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            completed = list(pool.map(_build_one, tasks, chunksize=8))
    temporary = manifest_out.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(completed)
    temporary.replace(manifest_out)
    return {
        "pairs": len(completed),
        "manifest_sha256": sha256_file(manifest_out),
        "output_dir": str(output_dir.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--source-root", dest="source_roots", action="append",
                        help="Override an image root, e.g. celebamask_hq=/kaggle/input/.../CelebA-HQ-img")
    args = parser.parse_args()
    print(json.dumps(build_pairs(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
