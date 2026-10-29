"""Manifest creation, loading, and split integrity validation."""

import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


class ManifestRow:
    def __init__(
        self,
        image_id: str,
        relative_hr_path: str,
        split: str,
        relative_mask_path: Optional[str] = None,
        original_celeba_id: Optional[str] = None,
    ):
        self.image_id = str(image_id)
        self.relative_hr_path = str(relative_hr_path)
        self.split = str(split)
        self.relative_mask_path = str(relative_mask_path) if relative_mask_path else None
        self.original_celeba_id = str(original_celeba_id) if original_celeba_id else None

    def to_dict(self) -> Dict[str, str]:
        res = {
            "image_id": self.image_id,
            "relative_hr_path": self.relative_hr_path,
            "split": self.split,
        }
        if self.relative_mask_path:
            res["relative_mask_path"] = self.relative_mask_path
        if self.original_celeba_id:
            res["original_celeba_id"] = self.original_celeba_id
        return res


def load_manifest(manifest_csv_path: str | Path) -> List[ManifestRow]:
    """Load a manifest CSV and return sorted list of ManifestRows."""
    rows: List[ManifestRow] = []
    with open(manifest_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                ManifestRow(
                    image_id=row["image_id"],
                    relative_hr_path=row["relative_hr_path"],
                    split=row["split"],
                    relative_mask_path=row.get("relative_mask_path"),
                    original_celeba_id=row.get("original_celeba_id"),
                )
            )
    rows.sort(key=lambda r: r.image_id)
    return rows


def save_manifest(rows: List[ManifestRow], out_csv_path: str | Path) -> str:
    """Save rows to CSV in deterministic order and return SHA-256 fingerprint."""
    rows_sorted = sorted(rows, key=lambda r: r.image_id)
    out_path = Path(out_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["image_id", "relative_hr_path", "split"]
    has_mask = any(r.relative_mask_path is not None for r in rows_sorted)
    has_orig = any(r.original_celeba_id is not None for r in rows_sorted)
    if has_mask:
        fieldnames.append("relative_mask_path")
    if has_orig:
        fieldnames.append("original_celeba_id")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows_sorted:
            writer.writerow(r.to_dict())

    # Compute checksum
    hasher = hashlib.sha256()
    with open(out_path, "rb") as f:
        hasher.update(f.read())
    return hasher.hexdigest()


def compute_manifest_checksum(manifest_csv_path: str | Path) -> str:
    """Compute SHA-256 checksum of a manifest CSV file."""
    hasher = hashlib.sha256()
    with open(manifest_csv_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_splits(rows: List[ManifestRow], images_root: Optional[str | Path] = None) -> None:
    """Validate uniqueness and disjointness of splits, and check image paths if root provided."""
    splits: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    split_paths: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}

    for r in rows:
        assert r.split in splits, f"Unknown split: {r.split}"
        assert r.image_id not in splits[r.split], f"Duplicate image_id {r.image_id} within split {r.split}"
        splits[r.split].add(r.image_id)
        split_paths[r.split].add(r.relative_hr_path)

        if images_root is not None:
            full_path = Path(images_root) / r.relative_hr_path
            assert full_path.is_file(), f"HR image file missing: {full_path}"

    # Verify disjointness across splits
    train_ids, val_ids, test_ids = splits["train"], splits["val"], splits["test"]
    assert train_ids.isdisjoint(val_ids), f"Train and Val share IDs: {train_ids & val_ids}"
    assert train_ids.isdisjoint(test_ids), f"Train and Test share IDs: {train_ids & test_ids}"
    assert val_ids.isdisjoint(test_ids), f"Val and Test share IDs: {val_ids & test_ids}"

    train_p, val_p, test_p = split_paths["train"], split_paths["val"], split_paths["test"]
    assert train_p.isdisjoint(val_p), f"Train and Val share paths: {train_p & val_p}"
    assert train_p.isdisjoint(test_p), f"Train and Test share paths: {train_p & test_p}"
    assert val_p.isdisjoint(test_p), f"Val and Test share paths: {val_p & test_p}"


def create_fixture_manifest(
    images_root: Path | str,
    fixture_files: List[Tuple[str, Path]],
    split_counts: Tuple[int, int, int] = (4, 2, 2),
) -> List[ManifestRow]:
    """Create a deterministic manifest partitioning the 8 fixture images into train/val/test."""
    images_root_path = Path(images_root).resolve()
    rows = []
    # 4 train, 2 val, 2 test
    for idx, (name, path) in enumerate(fixture_files):
        rel_path = path.resolve().relative_to(images_root_path).as_posix()
        if idx < split_counts[0]:
            split = "train"
        elif idx < split_counts[0] + split_counts[1]:
            split = "val"
        else:
            split = "test"
        rows.append(ManifestRow(image_id=name, relative_hr_path=rel_path, split=split))
    return rows

