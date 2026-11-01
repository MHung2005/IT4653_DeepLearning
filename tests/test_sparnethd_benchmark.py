"""Unit tests for fixed SPARNetHD benchmark selection, preset determinism, and protocol."""

import hashlib
from pathlib import Path
import random
import pytest
import torch

from face_sr.data.manifest import compute_manifest_checksum, load_manifest
from face_sr.eval.benchmark import (
    SPARNETHD_BENCHMARK_PRESETS,
    derive_benchmark_seed,
    generate_benchmark_input,
    get_or_create_benchmark_ids,
)
from face_sr.metrics import calculate_psnr, calculate_ssim


def test_benchmark_256_selection_and_manifest_integrity():
    manifest_path = Path("data/splits/manifest.csv")
    if not manifest_path.is_file():
        pytest.skip("Manifest file not present locally")

    checksum = compute_manifest_checksum(manifest_path)
    assert checksum == "f970543de6a055815e41166c13e188d130d694433a02d3d69d2e232b7b9dfe40"

    rows = load_manifest(manifest_path)
    split_by_id = {int(r.image_id): r.split for r in rows}

    ids_1, meta_1 = get_or_create_benchmark_ids(manifest_path, seed=42, num_samples=256)
    ids_2, meta_2 = get_or_create_benchmark_ids(manifest_path, seed=42, num_samples=256)

    # Determinism
    assert ids_1 == ids_2
    assert len(ids_1) == 256
    assert len(set(ids_1)) == 256

    # Strict split validation: ALL must be val, NONE from test or train
    splits_present = {split_by_id[img_id] for img_id in ids_1}
    assert splits_present == {"val"}, f"Benchmark contains non-val splits: {splits_present}"
    assert "test" not in splits_present
    assert "train" not in splits_present

    # Check metadata fields
    assert meta_1["selection_method"] == "deterministic_sha256_hash_ranking"
    assert meta_1["seed"] == 42
    assert meta_1["num_selected"] == 256


def test_benchmark_preset_seeding_and_determinism():
    hr = torch.rand(3, 256, 256)
    test_id = 9999

    for preset_name in SPARNETHD_BENCHMARK_PRESETS:
        # Calling twice should yield exact bitwise identical tensor
        lr_1 = generate_benchmark_input(hr, image_id=test_id, preset_name=preset_name, benchmark_seed=42)
        lr_2 = generate_benchmark_input(hr, image_id=test_id, preset_name=preset_name, benchmark_seed=42)

        assert torch.equal(lr_1, lr_2), f"Preset {preset_name} is non-deterministic!"
        assert lr_1.shape == (3, 64, 64)
        assert lr_1.min() >= 0.0
        assert lr_1.max() <= 1.0


def test_rng_isolation_and_differentiation():
    hr = torch.rand(3, 256, 256)

    # Seed before call
    random.seed(1234)
    expected_rand = random.random()
    random.seed(1234)

    # Call generator
    _ = generate_benchmark_input(hr, image_id=101, preset_name="sparnethd_mild", benchmark_seed=42)
    after_rand = random.random()

    # Generator should have restored random state cleanly
    assert expected_rand == after_rand

    # Different presets should yield distinct outputs
    lr_track_a = generate_benchmark_input(hr, image_id=101, preset_name="track_a")
    lr_mild = generate_benchmark_input(hr, image_id=101, preset_name="sparnethd_mild")
    lr_severe = generate_benchmark_input(hr, image_id=101, preset_name="sparnethd_severe")

    assert not torch.equal(lr_track_a, lr_mild)
    assert not torch.equal(lr_mild, lr_severe)


def test_benchmark_evaluation_metric_protocol():
    sr = torch.rand(1, 3, 256, 256)
    hr = torch.rand(1, 3, 256, 256)

    psnr, per_img_psnr = calculate_psnr(sr, hr, crop_border=4, data_range=1.0)
    ssim, per_img_ssim = calculate_ssim(sr, hr, crop_border=4, data_range=1.0)

    assert isinstance(psnr, float)
    assert isinstance(ssim, float)
    assert 0.0 <= ssim <= 1.0
    assert psnr > 0.0
    assert len(per_img_psnr) == 1
    assert len(per_img_ssim) == 1
