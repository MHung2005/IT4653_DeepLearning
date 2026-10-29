"""Tests for inference CLI and input handling."""

from PIL import Image
import torch
from face_sr.config import load_config
from face_sr.inference import load_input_image, run_inference
from face_sr.models.registry import build_model
from face_sr.train import save_checkpoint


def test_load_input_image_hr_and_lr(tmp_path):
    # Test HR input (256x256)
    hr_img = Image.new("RGB", (256, 256), color=(200, 100, 50))
    hr_path = tmp_path / "test_hr.png"
    hr_img.save(hr_path)

    lr_t, hr_t = load_input_image(hr_path)
    assert hr_t is not None
    assert hr_t.shape == (3, 256, 256)
    assert lr_t.shape == (3, 64, 64)

    # Test LR input (64x64)
    lr_img = Image.new("RGB", (64, 64), color=(50, 150, 200))
    lr_path = tmp_path / "test_lr.png"
    lr_img.save(lr_path)

    lr_t2, hr_t2 = load_input_image(lr_path)
    assert hr_t2 is None, "HR should be None when input is LR"
    assert lr_t2.shape == (3, 64, 64)


def test_run_inference_end_to_end(tmp_path):
    # Create dummy checkpoint
    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ckpt_path = tmp_path / "dummy_best.pt"
    save_checkpoint(model, optimizer, step=10, config=cfg, save_path=ckpt_path)

    # Test with HR image
    hr_img = Image.new("RGB", (256, 256), color=(128, 128, 128))
    hr_path = tmp_path / "input_hr.png"
    hr_img.save(hr_path)

    out_comp = tmp_path / "out_hr_comp.png"
    run_inference(ckpt_path, hr_path, out_comp, device=torch.device("cpu"))
    assert out_comp.is_file()

    with Image.open(out_comp) as img:
        assert img.size == (1024, 256), f"Expected 4 panels (1024x256), got {img.size}"

    # Test with LR image
    lr_img = Image.new("RGB", (64, 64), color=(100, 100, 100))
    lr_path = tmp_path / "input_lr.png"
    lr_img.save(lr_path)

    out_lr_comp = tmp_path / "out_lr_comp.png"
    run_inference(ckpt_path, lr_path, out_lr_comp, device=torch.device("cpu"))
    assert out_lr_comp.is_file()

    with Image.open(out_lr_comp) as img:
        assert img.size == (768, 256), f"Expected 3 panels (768x256), got {img.size}"

