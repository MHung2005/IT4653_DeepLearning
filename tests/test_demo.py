"""Tests for Gradio Demo Application (Milestone C)."""

from pathlib import Path
from PIL import Image
import torch

from demo.app import DemoInferenceEngine, build_app, collect_default_examples
from face_sr.config import load_config
from face_sr.models.registry import build_model
from face_sr.train import save_checkpoint


def test_demo_inference_engine_processing(tmp_path: Path):
    """Verify demo inference engine produces correct output shapes and handles HR/LR inputs."""
    # Create temporary checkpoints
    base_cfg = load_config("configs/residual_small.yaml")
    base_model = build_model(base_cfg)
    base_opt = torch.optim.Adam(base_model.parameters(), lr=1e-3)
    base_ckpt = tmp_path / "base.pt"
    save_checkpoint(base_model, base_opt, step=10, config=base_cfg, save_path=base_ckpt)

    attn_cfg = load_config("configs/face_attn_sr.yaml")
    attn_model = build_model(attn_cfg)
    attn_opt = torch.optim.Adam(attn_model.parameters(), lr=1e-3)
    attn_ckpt = tmp_path / "attn.pt"
    save_checkpoint(attn_model, attn_opt, step=10, config=attn_cfg, save_path=attn_ckpt)

    engine = DemoInferenceEngine(
        baseline_ckpt_path=base_ckpt,
        attention_ckpt_path=attn_ckpt,
        device=torch.device("cpu"),
    )

    # 1. Test HR 256x256 input
    hr_img = Image.new("RGB", (256, 256), color=(120, 100, 80))
    lr_disp, bicubic, base_out, attn_out, hr_out, text = engine.process_image(hr_img)

    assert lr_disp is not None and lr_disp.size == (256, 256)
    assert bicubic is not None and bicubic.size == (256, 256)
    assert base_out is not None and base_out.size == (256, 256)
    assert attn_out is not None and attn_out.size == (256, 256)
    assert hr_out is not None and hr_out.size == (256, 256)
    assert "Bicubic Baseline" in text
    assert "Baseline CNN" in text
    assert "Attention CNN" in text

    # 2. Test LR 64x64 input (without HR)
    lr_img = Image.new("RGB", (64, 64), color=(80, 80, 80))
    lr_disp2, bicubic2, base_out2, attn_out2, hr_out2, text2 = engine.process_image(lr_img)

    assert lr_disp2 is not None and lr_disp2.size == (256, 256)
    assert bicubic2 is not None and bicubic2.size == (256, 256)
    assert base_out2 is not None and base_out2.size == (256, 256)
    assert attn_out2 is not None and attn_out2.size == (256, 256)
    assert hr_out2 is None, "HR should be None when input is LR"
    assert "Không có Ground Truth HR" in text2


def test_demo_blocks_construction(tmp_path: Path):
    """Verify demo Gradio Blocks app can be constructed cleanly."""
    base_cfg = load_config("configs/residual_small.yaml")
    base_model = build_model(base_cfg)
    base_ckpt = tmp_path / "base.pt"
    save_checkpoint(base_model, torch.optim.Adam(base_model.parameters()), step=1, config=base_cfg, save_path=base_ckpt)

    attn_cfg = load_config("configs/face_attn_sr.yaml")
    attn_model = build_model(attn_cfg)
    attn_ckpt = tmp_path / "attn.pt"
    save_checkpoint(attn_model, torch.optim.Adam(attn_model.parameters()), step=1, config=attn_cfg, save_path=attn_ckpt)

    engine = DemoInferenceEngine(
        baseline_ckpt_path=base_ckpt,
        attention_ckpt_path=attn_ckpt,
        device=torch.device("cpu"),
    )
    examples = collect_default_examples()
    app = build_app(engine, examples[:2])
    assert app is not None


def test_demo_missing_checkpoint_fails_loudly(tmp_path: Path):
    """Verify DemoInferenceEngine fails with FileNotFoundError if any checkpoint is missing."""
    valid_base = tmp_path / "base.pt"
    base_cfg = load_config("configs/residual_small.yaml")
    base_model = build_model(base_cfg)
    save_checkpoint(base_model, torch.optim.Adam(base_model.parameters()), step=1, config=base_cfg, save_path=valid_base)

    missing_path = tmp_path / "non_existent.pt"

    import pytest

    with pytest.raises(FileNotFoundError, match="Baseline checkpoint not found"):
        DemoInferenceEngine(missing_path, valid_base, device=torch.device("cpu"))

    with pytest.raises(FileNotFoundError, match="Attention checkpoint not found"):
        DemoInferenceEngine(valid_base, missing_path, device=torch.device("cpu"))


def test_demo_swapped_checkpoint_fails_loudly(tmp_path: Path):
    """Verify DemoInferenceEngine raises ValueError if baseline has attention or attention lacks attention."""
    import pytest

    base_cfg = load_config("configs/residual_small.yaml")
    base_model = build_model(base_cfg)
    base_ckpt = tmp_path / "base.pt"
    save_checkpoint(base_model, torch.optim.Adam(base_model.parameters()), step=1, config=base_cfg, save_path=base_ckpt)

    attn_cfg = load_config("configs/face_attn_sr.yaml")
    attn_model = build_model(attn_cfg)
    attn_ckpt = tmp_path / "attn.pt"
    save_checkpoint(attn_model, torch.optim.Adam(attn_model.parameters()), step=1, config=attn_cfg, save_path=attn_ckpt)

    # Swapped: pass attention checkpoint as baseline
    with pytest.raises(ValueError, match="Baseline checkpoint .* has attention enabled"):
        DemoInferenceEngine(
            baseline_ckpt_path=attn_ckpt,
            attention_ckpt_path=attn_ckpt,
            device=torch.device("cpu"),
        )

    # Swapped: pass baseline checkpoint as attention
    with pytest.raises(ValueError, match="Attention checkpoint .* does not have attention enabled"):
        DemoInferenceEngine(
            baseline_ckpt_path=base_ckpt,
            attention_ckpt_path=base_ckpt,
            device=torch.device("cpu"),
        )


def test_demo_mismatched_checksum_fails_loudly(tmp_path: Path):
    """Verify DemoInferenceEngine raises ValueError if manifest checksums differ."""
    import pytest

    base_cfg = load_config("configs/residual_small.yaml")
    base_model = build_model(base_cfg)
    base_ckpt = tmp_path / "base.pt"
    save_checkpoint(
        base_model,
        torch.optim.Adam(base_model.parameters()),
        step=1,
        config=base_cfg,
        save_path=base_ckpt,
        manifest_checksum="hash_aaa",
    )

    attn_cfg = load_config("configs/face_attn_sr.yaml")
    attn_model = build_model(attn_cfg)
    attn_ckpt = tmp_path / "attn.pt"
    save_checkpoint(
        attn_model,
        torch.optim.Adam(attn_model.parameters()),
        step=1,
        config=attn_cfg,
        save_path=attn_ckpt,
        manifest_checksum="hash_bbb",
    )

    with pytest.raises(ValueError, match="Manifest checksum mismatch"):
        DemoInferenceEngine(
            baseline_ckpt_path=base_ckpt,
            attention_ckpt_path=attn_ckpt,
            device=torch.device("cpu"),
        )

