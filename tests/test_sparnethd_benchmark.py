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


def test_frozen_benchmark_strict_validation(tmp_path):
    import json
    from face_sr.eval.benchmark import load_and_validate_frozen_benchmark

    manifest_path = Path("data/splits/manifest.csv")
    benchmark_json_path = Path("data/benchmarks/val_sparnethd_256.json")
    if not manifest_path.is_file() or not benchmark_json_path.is_file():
        pytest.skip("Manifest or benchmark json not present locally")

    # 1. Valid frozen benchmark passes cleanly
    ids, meta = load_and_validate_frozen_benchmark(
        benchmark_json_path=benchmark_json_path,
        manifest_path=manifest_path,
        expected_seed=42,
        expected_num_samples=256,
        expected_split="val",
    )
    assert len(ids) == 256

    # 2. Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_and_validate_frozen_benchmark(
            benchmark_json_path=tmp_path / "non_existent.json",
            manifest_path=manifest_path,
        )

    # 3. Tampered sample count raises ValueError
    tampered_json = tmp_path / "tampered_count.json"
    with open(benchmark_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    bad_data = dict(data)
    bad_data["selected_ids"] = bad_data["selected_ids"][:100]
    bad_data["num_selected"] = 100
    with open(tampered_json, "w", encoding="utf-8") as f:
        json.dump(bad_data, f)

    with pytest.raises(ValueError, match="sample count mismatch"):
        load_and_validate_frozen_benchmark(
            benchmark_json_path=tampered_json,
            manifest_path=manifest_path,
            expected_num_samples=256,
        )

    # 4. Tampered manifest checksum raises ValueError
    bad_checksum_json = tmp_path / "tampered_checksum.json"
    bad_ck_data = dict(data)
    bad_ck_data["manifest_checksum"] = "bad" * 16
    with open(bad_checksum_json, "w", encoding="utf-8") as f:
        json.dump(bad_ck_data, f)

    with pytest.raises(ValueError, match="Manifest checksum mismatch"):
        load_and_validate_frozen_benchmark(
            benchmark_json_path=bad_checksum_json,
            manifest_path=manifest_path,
        )

    # 5. Non-val ID in benchmark raises ValueError
    rows = load_manifest(manifest_path)
    test_id = next(int(r.image_id) for r in rows if r.split == "test")
    bad_id_json = tmp_path / "bad_id.json"
    bad_id_data = dict(data)
    bad_id_data["selected_ids"] = list(bad_id_data["selected_ids"])
    bad_id_data["selected_ids"][0] = test_id
    with open(bad_id_json, "w", encoding="utf-8") as f:
        json.dump(bad_id_data, f)

    with pytest.raises(ValueError, match="belongs to split 'test'"):
        load_and_validate_frozen_benchmark(
            benchmark_json_path=bad_id_json,
            manifest_path=manifest_path,
        )

    # 6. Duplicate ID raises ValueError
    dup_id_json = tmp_path / "dup_id.json"
    dup_id_data = dict(data)
    dup_id_data["selected_ids"] = list(dup_id_data["selected_ids"])
    dup_id_data["selected_ids"][1] = dup_id_data["selected_ids"][0]
    with open(dup_id_json, "w", encoding="utf-8") as f:
        json.dump(dup_id_data, f)

    with pytest.raises(ValueError, match="Duplicate IDs detected"):
        load_and_validate_frozen_benchmark(
            benchmark_json_path=dup_id_json,
            manifest_path=manifest_path,
        )

    # 7. Replacing one val ID with another val ID raises ValueError (breaks exact deterministic hash order)
    val_ids_all = [int(r.image_id) for r in rows if r.split == "val"]
    unselected_val_id = next(i for i in val_ids_all if i not in set(data["selected_ids"]))
    subst_val_json = tmp_path / "subst_val.json"
    subst_val_data = dict(data)
    subst_val_data["selected_ids"] = list(subst_val_data["selected_ids"])
    subst_val_data["selected_ids"][0] = unselected_val_id
    with open(subst_val_json, "w", encoding="utf-8") as f:
        json.dump(subst_val_data, f)

    with pytest.raises(ValueError, match="do not match the exact deterministic hash ranking order"):
        load_and_validate_frozen_benchmark(
            benchmark_json_path=subst_val_json,
            manifest_path=manifest_path,
        )

    # 8. Modifying a preset configuration in JSON raises ValueError
    tampered_preset_json = tmp_path / "tampered_preset.json"
    t_preset_data = dict(data)
    import copy
    t_preset_data["preset_configurations"] = copy.deepcopy(t_preset_data["preset_configurations"])
    t_preset_data["preset_configurations"]["sparnethd_mild"]["noise_sigma_range"] = [0.0, 99.0]
    with open(tampered_preset_json, "w", encoding="utf-8") as f:
        json.dump(t_preset_data, f)

    with pytest.raises(ValueError, match="preset_configurations mismatch"):
        load_and_validate_frozen_benchmark(
            benchmark_json_path=tampered_preset_json,
            manifest_path=manifest_path,
        )


def test_comparison_strip_rendering():
    from PIL import Image
    from tools.evaluate_sparnethd_benchmark import render_comparison_strip

    img = Image.new("RGB", (64, 64), color="blue")
    panels = [
        ("HR", img, "256x256"),
        ("LR", img, "mild (64x64)"),
        ("Bicubic", img, "28.5dB / 0.85"),
        ("Model", img, "31.2dB / 0.88"),
    ]
    strip = render_comparison_strip(panels)
    assert strip.size[0] == 64 * 4
    assert strip.size[1] > 64
