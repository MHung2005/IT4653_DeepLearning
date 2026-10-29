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


def test_prepare_manifest_strict_partition_parsing(tmp_path):
    from tools.prepare_manifest import parse_celeba_splits

    img_dir = tmp_path / "img"
    img_dir.mkdir()
    (img_dir / "00001.jpg").write_text("dummy")

    mapping = tmp_path / "mapping.txt"
    mapping.write_text("idx orig_file\n1 000001.jpg\n")

    # Invalid partition ID (e.g. 9)
    bad_partition = tmp_path / "bad_partition.txt"
    bad_partition.write_text("000001.jpg 9\n")

    with pytest.raises(ValueError, match="Invalid partition ID"):
        parse_celeba_splits(img_dir, mapping, bad_partition)

    # Missing from partition
    missing_partition = tmp_path / "missing_partition.txt"
    missing_partition.write_text("999999.jpg 0\n")

    with pytest.raises(KeyError, match="not found in partition file"):
        parse_celeba_splits(img_dir, mapping, missing_partition)

