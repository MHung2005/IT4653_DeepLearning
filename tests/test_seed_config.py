"""Unit tests for seed reproducibility and configuration handling."""

import os
import torch
from face_sr.config import load_config, validate_config
from face_sr.seed import seed_everything, get_environment_report, get_git_commit_hash


def test_seed_everything_determinism():
    seed_everything(123)
    t1 = torch.randn(5, 5)
    seed_everything(123)
    t2 = torch.randn(5, 5)
    assert torch.equal(t1, t2), "Tensors with same seed must be identical"


def test_config_loading_and_validation():
    cfg = load_config("configs/base.yaml")
    assert cfg["scale"] == 4
    assert cfg["input_size"] == 64
    assert cfg["output_size"] == 256
    validate_config(cfg)


def test_missing_config_raises_file_not_found():
    import pytest
    with pytest.raises(FileNotFoundError):
        load_config("non_existent_config_path.yaml")


def test_environment_report():
    report = get_environment_report()
    assert "torch_version" in report
    assert "torchvision_version" in report
    assert report["implementation_plan_version"] == "2.0"


def test_get_git_commit_hash_env_override(monkeypatch):
    dummy_sha = "a" * 40
    monkeypatch.setenv("FACE_SR_GIT_COMMIT", dummy_sha)
    assert get_git_commit_hash() == dummy_sha

    # Test invalid env override falls back
    monkeypatch.setenv("FACE_SR_GIT_COMMIT", "invalid_short_sha")
    actual_commit = get_git_commit_hash()
    assert actual_commit != "invalid_short_sha"

    monkeypatch.delenv("FACE_SR_GIT_COMMIT", raising=False)
    assert get_git_commit_hash() == actual_commit
