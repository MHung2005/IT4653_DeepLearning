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


def test_run_comparative_dual_inference(tmp_path):
    # Create baseline and attention dummy checkpoints
    base_cfg = load_config("configs/residual_small.yaml")
    base_model = build_model(base_cfg)
    base_opt = torch.optim.Adam(base_model.parameters(), lr=1e-3)
    base_ckpt = tmp_path / "dummy_base.pt"
    save_checkpoint(base_model, base_opt, step=10, config=base_cfg, save_path=base_ckpt)

    attn_cfg = load_config("configs/face_attn_sr.yaml")
    attn_model = build_model(attn_cfg)
    attn_opt = torch.optim.Adam(attn_model.parameters(), lr=1e-3)
    attn_ckpt = tmp_path / "dummy_attn.pt"
    save_checkpoint(attn_model, attn_opt, step=10, config=attn_cfg, save_path=attn_ckpt)

    hr_img = Image.new("RGB", (256, 256), color=(150, 150, 150))
    hr_path = tmp_path / "input_hr.png"
    hr_img.save(hr_path)

    # 5 panels with HR: LR (NN) | Bicubic | Baseline | Attention | HR
    out_5p = tmp_path / "out_5p.png"
    run_inference(
        checkpoint_path=base_ckpt,
        input_path=hr_path,
        output_path=out_5p,
        attention_checkpoint_path=attn_ckpt,
        device=torch.device("cpu"),
    )
    assert out_5p.is_file()
    with Image.open(out_5p) as img:
        assert img.size == (1280, 256), f"Expected 5 panels (1280x256), got {img.size}"

    # 4 panels without HR: LR (NN) | Bicubic | Baseline | Attention
    lr_img = Image.new("RGB", (64, 64), color=(80, 80, 80))
    lr_path = tmp_path / "input_lr.png"
    lr_img.save(lr_path)

    out_4p = tmp_path / "out_4p.png"
    run_inference(
        checkpoint_path=base_ckpt,
        input_path=lr_path,
        output_path=out_4p,
        attention_checkpoint_path=attn_ckpt,
        device=torch.device("cpu"),
    )
    assert out_4p.is_file()
    with Image.open(out_4p) as img:
        assert img.size == (1024, 256), f"Expected 4 panels (1024x256), got {img.size}"


