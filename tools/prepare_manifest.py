"""Prepare manifest CSV files for CelebAMask-HQ or synthetic fixtures."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional

from face_sr.data.fixtures import save_fixture_images
from face_sr.data.manifest import ManifestRow, create_fixture_manifest, save_manifest, validate_splits


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare dataset split manifest")
    parser.add_argument("--images-root", type=str, default=None, help="Root folder containing HR image files")
    parser.add_argument("--mapping", type=str, default=None, help="CelebA-HQ-to-CelebA-mapping.txt")
    parser.add_argument("--partition", type=str, default=None, help="list_eval_partition.txt")
    parser.add_argument("--output", "--out", dest="output", type=str, default="data/splits", help="Output directory for manifests")
    parser.add_argument("--synthetic-fixtures", action="store_true", help="Generate 8 deterministic fixture images and manifest")
    return parser.parse_args()


def prepare_synthetic_fixtures(out_dir: Path) -> Path:
    fixture_dir = out_dir / "synthetic_fixtures"
    saved = save_fixture_images(fixture_dir, size=256)
    rows = create_fixture_manifest(fixture_dir, saved)
    manifest_path = out_dir / "fixtures_manifest.csv"
    checksum = save_manifest(rows, manifest_path)
    validate_splits(rows, images_root=fixture_dir)
    print(f"Generated 8 synthetic fixture images in {fixture_dir}")
    print(f"Saved fixture manifest to {manifest_path} (SHA-256: {checksum[:12]})")
    return manifest_path


def parse_celeba_splits(
    images_root: Path,
    mapping_path: Path,
    partition_path: Path,
) -> List[ManifestRow]:
    # Partition file: "orig_filename partition_id" (0: train, 1: val, 2: test)
    partition_map: Dict[str, str] = {}
    with open(partition_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 2:
                raise ValueError(f"Malformed line {line_num} in partition file {partition_path}: '{line.strip()}'")
            orig_filename, p_id = parts[0], parts[1]
            if p_id == "0":
                partition_map[orig_filename] = "train"
            elif p_id == "1":
                partition_map[orig_filename] = "val"
            elif p_id == "2":
                partition_map[orig_filename] = "test"
            else:
                raise ValueError(
                    f"Invalid partition ID '{p_id}' on line {line_num} of {partition_path} for '{orig_filename}'. Expected 0, 1, or 2."
                )

    # Mapping file: mapping from CelebA-HQ filename/idx to original CelebA filename
    rows: List[ManifestRow] = []
    with open(mapping_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    # Skip header if present
    header = lines[0].lower()
    start_idx = 1 if "orig" in header or "idx" in header else 0

    for line in lines[start_idx:]:
        parts = line.split()
        if len(parts) < 2:
            continue
        # Format usually: idx orig_idx orig_file or idx orig_file
        idx_str = parts[0]
        orig_file = parts[-1]
        hq_filename = f"{idx_str}.jpg" if not idx_str.endswith(".jpg") else idx_str

        # Check if file exists in images_root
        if not (images_root / hq_filename).is_file():
            # Try without leading zeros or with zero padding to 5 digits
            padded = f"{int(idx_str):05d}.jpg" if idx_str.isdigit() else idx_str
            if (images_root / padded).is_file():
                hq_filename = padded

        if orig_file not in partition_map:
            raise KeyError(
                f"Original CelebA image '{orig_file}' (mapped from CelebA-HQ image '{hq_filename}') "
                f"not found in partition file {partition_path}."
            )
        split = partition_map[orig_file]
        rows.append(
            ManifestRow(
                image_id=Path(hq_filename).stem,
                relative_hr_path=hq_filename,
                split=split,
                original_celeba_id=orig_file,
            )
        )

    split_counts = {"train": 0, "val": 0, "test": 0}
    for r in rows:
        split_counts[r.split] += 1
    print(
        f"Manifest partition distribution: Train={split_counts['train']}, "
        f"Val={split_counts['val']}, Test={split_counts['test']} (Total={len(rows)})"
    )
    return rows


def main():
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_fixtures:
        prepare_synthetic_fixtures(out_dir)
        return

    if args.images_root is None:
        print("No images-root specified. Creating synthetic fixtures by default.")
        prepare_synthetic_fixtures(out_dir)
        return

    images_root = Path(args.images_root)
    assert images_root.is_dir(), f"images-root directory not found: {images_root}"

    if args.mapping and args.partition:
        rows = parse_celeba_splits(images_root, Path(args.mapping), Path(args.partition))
    else:
        # Fallback: scan images_root directly and create deterministic split
        print(
            "[WARNING] Official mapping/partition files not provided. "
            "Creating custom image-level 80/10/10 split (NOT official CelebA split and NOT guaranteed identity-disjoint)."
        )
        files = sorted([p.name for p in images_root.glob("*.jpg")] + [p.name for p in images_root.glob("*.png")])
        assert len(files) > 0, f"No images found in {images_root}"
        rows = []
        n_total = len(files)
        n_train = int(n_total * 0.8)
        n_val = int(n_total * 0.1)
        for i, fname in enumerate(files):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            else:
                split = "test"
            rows.append(ManifestRow(image_id=Path(fname).stem, relative_hr_path=fname, split=split))

    manifest_path = out_dir / "manifest.csv"
    checksum = save_manifest(rows, manifest_path)
    validate_splits(rows, images_root=images_root)
    print(f"Generated manifest with {len(rows)} samples at {manifest_path} (SHA-256: {checksum[:12]})")


if __name__ == "__main__":
    main()

