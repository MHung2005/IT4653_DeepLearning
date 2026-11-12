"""Build a source-aware manifest without copying image files."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from tools.audit_celeba import audit


FIELDS = ("source", "image_id", "split", "relative_hr_path")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def ffhq_split(image_id: int) -> str:
    if not 0 <= image_id < 70000:
        raise ValueError(f"FFHQ ID out of expected range: {image_id}")
    if image_id < 60000:
        return "train"
    if image_id < 65000:
        return "val"
    return "test"


def ffhq_rows(images_root: Path) -> list[dict[str, str]]:
    if not images_root.is_dir():
        raise FileNotFoundError(f"FFHQ root not found: {images_root}")
    by_id: dict[int, Path] = {}
    for image in images_root.rglob("*"):
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if not image.stem.isdecimal():
            raise ValueError(f"FFHQ image filename must be a numeric ID: {image}")
        image_id = int(image.stem)
        ffhq_split(image_id)
        if image_id in by_id:
            raise ValueError(f"Duplicate FFHQ ID {image_id}: {by_id[image_id]} and {image}")
        by_id[image_id] = image
    if set(by_id) != set(range(70000)):
        missing = sorted(set(range(70000)) - set(by_id))[:5]
        raise ValueError(f"Expected all 70,000 FFHQ IDs; found {len(by_id)}; first missing: {missing}")
    return [
        {
            "source": "ffhq",
            "image_id": str(image_id),
            "split": ffhq_split(image_id),
            "relative_hr_path": by_id[image_id].relative_to(images_root).as_posix(),
        }
        for image_id in sorted(by_id)
    ]


def celeba_rows(manifest: Path) -> list[dict[str, str]]:
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return [
            {
                "source": "celebamask_hq",
                "image_id": row["image_id"],
                "split": row["split"],
                "relative_hr_path": row["relative_hr_path"],
            }
            for row in reader
        ]


def prepare(
    celeba_manifest: Path,
    celeba_root: Path,
    output_dir: Path,
    ffhq_root: Path | None = None,
) -> dict:
    celeba_audit = audit(celeba_manifest, celeba_root)
    rows = celeba_rows(celeba_manifest)
    roots = {"celebamask_hq": str(celeba_root.resolve())}
    source_counts = {"celebamask_hq": celeba_audit["counts"]}
    if ffhq_root is not None:
        extra = ffhq_rows(ffhq_root)
        rows.extend(extra)
        roots["ffhq"] = str(ffhq_root.resolve())
        source_counts["ffhq"] = {
            split: sum(row["split"] == split for row in extra)
            for split in ("train", "val", "test")
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = output_dir / "manifest.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "status": "combined" if ffhq_root is not None else "celeba_only_preflight",
        "roots": roots,
        "source_counts": source_counts,
        "source_celeba_manifest_sha256": celeba_audit["manifest_sha256"],
        "combined_manifest_sha256": hashlib.sha256(manifest_out.read_bytes()).hexdigest(),
        "total_rows": len(rows),
    }
    (output_dir / "sources.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--celeba-manifest", type=Path, required=True)
    parser.add_argument("--celeba-root", type=Path, required=True)
    parser.add_argument("--ffhq-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    result = prepare(args.celeba_manifest, args.celeba_root, args.output_dir, args.ffhq_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
