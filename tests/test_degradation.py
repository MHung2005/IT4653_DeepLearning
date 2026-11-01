"""Tests for degradation, downsampling, and bicubic consistency."""

import random

import pytest
import torch
from face_sr.data.dataset import FaceSRDataset
from face_sr.data.degrade import bicubic_upsample, sparnethd_style_degrade, track_a_degrade
from face_sr.data.fixtures import create_fixture_image
from face_sr.train import initialize_from_ema_checkpoint


def test_track_a_determinism():
    hr = create_fixture_image("horizontal_gradient", size=256)
    lr1 = track_a_degrade(hr, lr_size=64)
    lr2 = track_a_degrade(hr, lr_size=64)
    assert torch.equal(lr1, lr2), "Track A degradation must be deterministic"
    assert lr1.shape == (3, 64, 64)
    assert 0.0 <= lr1.min() and lr1.max() <= 1.0


def test_bicubic_skip_identity():
    lr = torch.rand(2, 3, 64, 64)
    up1 = bicubic_upsample(lr, hr_size=256)
    up2 = bicubic_upsample(lr, hr_size=256)
    assert torch.equal(up1, up2), "Bicubic upsampler must produce identical results"
    assert up1.shape == (2, 3, 256, 256)


def test_track_a_default_behavior():
    """Verify legacy Track A behavior remains the default for datasets."""
    dataset = FaceSRDataset(synthetic=True, split="train")
    sample = dataset[0]
    expected_lr = track_a_degrade(sample["hr"])
    assert torch.equal(sample["lr"], expected_lr), "Default dataset must produce standard Track A bicubic downsampling"


def test_sparnethd_style_degradation_is_reproducible_and_valid():
    hr = create_fixture_image("horizontal_gradient", size=256)
    random.seed(19)
    torch.manual_seed(19)
    first = sparnethd_style_degrade(hr)
    random.seed(19)
    torch.manual_seed(19)
    second = sparnethd_style_degrade(hr)
    assert torch.equal(first, second)
    assert first.shape == (3, 64, 64)
    assert torch.isfinite(first).all()
    assert 0 <= first.min() <= first.max() <= 1
    assert not torch.equal(first, track_a_degrade(hr))

    # Test with custom config
    custom_cfg = {
        "gaussian_blur_radius": [1.5, 1.5],
        "intermediate_size_range": [48, 48],
        "noise_sigma_range": [0.0, 0.0],
        "jpeg_quality_range": [80, 80],
    }
    random.seed(42)
    torch.manual_seed(42)
    custom_first = sparnethd_style_degrade(hr, config=custom_cfg)
    random.seed(42)
    torch.manual_seed(42)
    custom_second = sparnethd_style_degrade(hr, config=custom_cfg)
    assert torch.equal(custom_first, custom_second)
    assert custom_first.shape == (3, 64, 64)


def test_sparnethd_style_is_train_only():
    train = FaceSRDataset(synthetic=True, split="train", train_degradation="sparnet_hd", track_a_probability=0)
    val = FaceSRDataset(synthetic=True, split="val", train_degradation="sparnet_hd", track_a_probability=0)
    assert not torch.equal(train[0]["lr"], track_a_degrade(train[0]["hr"]))
    assert torch.equal(val[0]["lr"], track_a_degrade(val[0]["hr"]))


def test_initialize_from_ema_requires_ema_and_loads_strictly(tmp_path):
    from face_sr.train import apply_ema_initialization

    model = torch.nn.Conv2d(3, 3, 1)
    path = tmp_path / "model.pt"
    torch.save({"step": 30, "model_state_dict": model.state_dict()}, path)
    with pytest.raises(ValueError, match="ema_state_dict"):
        initialize_from_ema_checkpoint(model, path)

    # Test strict loading failure on mismatched keys
    wrong_keys = {"different_param": torch.ones(1)}
    torch.save({"step": 30, "ema_state_dict": wrong_keys}, path)
    with pytest.raises(RuntimeError):
        initialize_from_ema_checkpoint(model, path)

    expected = {key: torch.ones_like(value) for key, value in model.state_dict().items()}
    torch.save({"step": 30, "ema_state_dict": expected}, path)
    cfg = {"train": {}}
    source = apply_ema_initialization(model, cfg, path)
    assert source["source_step"] == 30
    assert len(source["sha256"]) == 64
    assert cfg["train"]["initialization"]["weights"] == "ema"
    assert cfg["train"]["initialization"]["sha256"] == source["sha256"]
    for key, value in model.state_dict().items():
        assert torch.equal(value, expected[key])


def test_resume_training_checkpoint_regimes(tmp_path):
    from face_sr.train import resume_training_checkpoint

    model = torch.nn.Conv2d(3, 3, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 1. Attempting to resume a Track A checkpoint into SPARNetHD config raises ValueError
    track_a_ckpt = tmp_path / "track_a.pt"
    torch.save({
        "step": 1000,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": {"data": {"train_degradation": "track_a"}},
    }, track_a_ckpt)

    sparnet_cfg = {"data": {"train_degradation": "sparnet_hd"}, "train": {}}
    with pytest.raises(ValueError, match="Cannot resume a Track A checkpoint as SPARNetHD-style fine-tuning; use --init-ema"):
        resume_training_checkpoint(track_a_ckpt, model, optimizer, sparnet_cfg)

    # 2. Resuming SPARNetHD checkpoint restores step and preserves initialization provenance
    sparnet_ckpt = tmp_path / "sparnet.pt"
    init_provenance = {"weights": "ema", "source_step": 30000, "sha256": "abcdef123456"}
    torch.save({
        "step": 2000,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_psnr": 31.5,
        "best_val_step": 2000,
        "config": {
            "data": {"train_degradation": "sparnet_hd"},
            "train": {"initialization": init_provenance},
        },
    }, sparnet_ckpt)

    start_step, best_psnr, best_step = resume_training_checkpoint(sparnet_ckpt, model, optimizer, sparnet_cfg)
    assert start_step == 2000
    assert best_psnr == 31.5
    assert best_step == 2000
    assert sparnet_cfg["train"]["initialization"] == init_provenance


def test_config_validation_for_sparnethd():
    from face_sr.config import load_config, validate_config

    cfg = load_config("configs/face_swinir_sparnethd_finetune.yaml")
    validate_config(cfg)

    # Invalid degradation name
    bad_cfg = load_config("configs/face_swinir_sparnethd_finetune.yaml")
    bad_cfg["data"]["train_degradation"] = "unknown_degradation"
    with pytest.raises(ValueError, match="train_degradation"):
        validate_config(bad_cfg)

    # Inverted blur range
    bad_blur = load_config("configs/face_swinir_sparnethd_finetune.yaml")
    bad_blur["data"]["sparnet_hd"]["gaussian_blur_radius"] = [2.0, 0.5]
    with pytest.raises(ValueError, match="gaussian_blur_radius"):
        validate_config(bad_blur)

    # Intermediate size exceeding input_size
    bad_size = load_config("configs/face_swinir_sparnethd_finetune.yaml")
    bad_size["data"]["sparnet_hd"]["intermediate_size_range"] = [32, 128]
    with pytest.raises(ValueError, match="intermediate_size_range"):
        validate_config(bad_size)

    bad_motion = load_config("configs/face_swinir_sparnethd_finetune.yaml")
    bad_motion["data"]["sparnet_hd"]["motion_blur_sizes"] = [7]
    with pytest.raises(ValueError, match="motion_blur_sizes"):
        validate_config(bad_motion)

    bad_jpeg = load_config("configs/face_swinir_sparnethd_finetune.yaml")
    bad_jpeg["data"]["sparnet_hd"]["jpeg_quality_range"] = [50.5, 95]
    with pytest.raises(ValueError, match="jpeg_quality_range"):
        validate_config(bad_jpeg)

    bad_gaussian = load_config("configs/face_swinir_sparnethd_finetune.yaml")
    bad_gaussian["data"]["sparnet_hd"]["gaussian_blur_radius"] = ["invalid", 2.0]
    with pytest.raises(ValueError, match="gaussian_blur_radius"):
        validate_config(bad_gaussian)

