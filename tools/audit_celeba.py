"""Read-only audit of the existing CelebAMask-HQ manifest and image files."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


REQUIRED = {"image_id", "relative_hr_path", "split"}
SPLITS = {"train", "val", "test"}


def audit(manifest: Path, images_root: Path) -> dict:
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    if not images_root.is_dir():
        raise FileNotFoundError(f"Image root not found: {images_root}")

    seen_ids = set()
    seen_paths = set()
    counts = Counter()
    missing = []
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not REQUIRED.issubset(reader.fieldnames):
            raise ValueError(f"Manifest must contain {sorted(REQUIRED)}")
        for line, row in enumerate(reader, start=2):
            image_id = row["image_id"].strip()
            relative = Path(row["relative_hr_path"].strip())
            split = row["split"].strip()
            if not image_id or not relative.name or split not in SPLITS:
                raise ValueError(f"Invalid row at line {line}")
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Path escapes image root at line {line}: {relative}")
            if image_id in seen_ids:
                raise ValueError(f"Duplicate image_id at line {line}: {image_id}")
            if str(relative) in seen_paths:
                raise ValueError(f"Image appears in multiple rows at line {line}: {relative}")
            seen_ids.add(image_id)
            seen_paths.add(str(relative))
            counts[split] += 1
            if not (images_root / relative).is_file():
                missing.append(str(relative))

    if missing:
        raise FileNotFoundError(f"{len(missing)} manifest images missing; first: {missing[:5]}")
    if any(counts[split] == 0 for split in SPLITS):
        raise ValueError(f"Empty split: {dict(counts)}")

    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    return {
        "manifest": str(manifest.resolve()),
        "images_root": str(images_root.resolve()),
        "manifest_sha256": digest,
        "counts": {split: counts[split] for split in ("train", "val", "test")},
        "total": sum(counts.values()),
        "missing_files": 0,
        "unique_ids": len(seen_ids),
        "unique_paths": len(seen_paths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest, args.images_root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
