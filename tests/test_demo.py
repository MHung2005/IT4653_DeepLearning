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
    base_ckpt = tmp_path / "base.pt"
    attn_ckpt = tmp_path / "attn.pt"
    engine = DemoInferenceEngine(
        baseline_ckpt_path=base_ckpt,
        attention_ckpt_path=attn_ckpt,
        device=torch.device("cpu"),
    )
    examples = collect_default_examples()
    app = build_app(engine, examples[:2])
    assert app is not None
