"""Unit tests for blind review evaluation logic (E3 vs 5k)."""

from pathlib import Path
import pytest
from PIL import Image
import torch

from tools.evaluate_real_lr_e4c import (
    create_balanced_pairs,
    load_swinir_ema_model,
    render_blind_sheet,
    get_render_font,
    run_blind_e3_vs_5k,
)


def test_create_balanced_pairs():
    # 30 items
    pairs = create_balanced_pairs(num_samples=30, seed=42)
    assert len(pairs) == 30
    a_is_e3 = sum(1 for a, b in pairs if a == "e3")
    a_is_5k = sum(1 for a, b in pairs if a == "5k")
    assert a_is_e3 == 15
    assert a_is_5k == 15

    # Reproducibility with same seed
    pairs2 = create_balanced_pairs(num_samples=30, seed=42)
    assert pairs == pairs2

    # Different seed yields different sequence
    pairs3 = create_balanced_pairs(num_samples=30, seed=123)
    assert pairs != pairs3
    assert sum(1 for a, b in pairs3 if a == "e3") == 15

    # Odd count rejected
    with pytest.raises(ValueError, match="must be even"):
        create_balanced_pairs(num_samples=31, seed=42)


def test_load_swinir_ema_model_verification(tmp_path):
    import hashlib
    ckpt_path = tmp_path / "mock.pt"
    torch.save(
        {
            "step": 5000,
            "ema_state_dict": {},
        },
        ckpt_path,
    )
    actual_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # Step mismatch (with matching SHA)
    with pytest.raises(ValueError, match="Step mismatch"):
        load_swinir_ema_model(
            checkpoint_path=ckpt_path,
            config_path=Path("configs/face_swinir.yaml"),
            device=torch.device("cpu"),
            expected_step=30000,
            expected_sha256=actual_sha,
        )

    # SHA mismatch
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_swinir_ema_model(
            checkpoint_path=ckpt_path,
            config_path=Path("configs/face_swinir.yaml"),
            device=torch.device("cpu"),
            expected_step=5000,
            expected_sha256="wrong_hash",
        )


def test_render_blind_sheet():
    lr = Image.new("RGB", (256, 256), "gray")
    bic = Image.new("RGB", (256, 256), "blue")
    a = Image.new("RGB", (256, 256), "green")
    b = Image.new("RGB", (256, 256), "red")
    font = get_render_font(14)

    sheet = render_blind_sheet(lr, bic, a, b, font)
    assert sheet.size == (1024, 288)
    assert sheet.mode == "RGB"


def test_safety_check_overwriting_forbidden(tmp_path):
    root = tmp_path / "real_lr_e4c"
    root.mkdir()
    (root / "blind_review").mkdir()

    with pytest.raises(ValueError, match="Cannot overwrite existing"):
        run_blind_e3_vs_5k(
            items=[],
            root=root,
            review_dir=root / "blind_review",
        )
