"""Tests for manifest handling, relative paths, and split disjointness."""

import pytest
from face_sr.data.fixtures import get_all_fixture_images, save_fixture_images
from face_sr.data.manifest import (
    ManifestRow,
    create_fixture_manifest,
    load_manifest,
    save_manifest,
    validate_splits,
)


def test_fixture_manifest_and_disjointness(tmp_path):
    fixtures_dir = tmp_path / "fixtures"
    saved = save_fixture_images(fixtures_dir, size=256)
    assert len(saved) == 8

    rows = create_fixture_manifest(fixtures_dir, saved, split_counts=(4, 2, 2))
    manifest_csv = tmp_path / "manifest.csv"
    checksum = save_manifest(rows, manifest_csv)
    assert len(checksum) == 64

    loaded_rows = load_manifest(manifest_csv)
    assert len(loaded_rows) == 8
    validate_splits(loaded_rows, images_root=fixtures_dir)

    train_ids = {r.image_id for r in loaded_rows if r.split == "train"}
    val_ids = {r.image_id for r in loaded_rows if r.split == "val"}
    test_ids = {r.image_id for r in loaded_rows if r.split == "test"}
    assert len(train_ids) == 4
    assert len(val_ids) == 2
    assert len(test_ids) == 2
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_overlapping_splits_raise_error():
    rows = [
        ManifestRow(image_id="img1", relative_hr_path="img1.jpg", split="train"),
        ManifestRow(image_id="img1", relative_hr_path="img1.jpg", split="val"),
    ]
    with pytest.raises(AssertionError):
        validate_splits(rows)
