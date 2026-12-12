"""Checks for the frozen FaceSwinIR demo's checkpoint and input handling."""

from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import torch

from demo.phase_e_app import HYBRID_OPTION, PhaseE4DemoEngine, restore_for_demo
from face_sr.config import load_config
from face_sr.models.registry import build_model
from face_sr.realesrgan import RealESRGANUpscaler


def make_checkpoints(tmp_path, with_ema=True):
    baseline_config = load_config("configs/residual_small.yaml")
    swinir_config = load_config("configs/face_swinir_tiny.yaml")
    baseline = build_model(baseline_config)
    swinir = build_model(swinir_config)
    raw = swinir.state_dict()
    ema = {key: value.clone() for key, value in raw.items()}
    ema["conv_last.bias"] += 0.1
    baseline_path = tmp_path / "baseline.pt"
    swinir_path = tmp_path / "swinir.pt"
    torch.save(
        {
            "config": baseline_config,
            "model_state_dict": baseline.state_dict(),
            "manifest_checksum": "same-manifest",
        },
        baseline_path,
    )
    payload = {
        "config": swinir_config,
        "model_state_dict": raw,
        "manifest_checksum": "same-manifest",
        "step": 1,
    }
    if with_ema:
        payload["ema_state_dict"] = ema
    torch.save(payload, swinir_path)
    return baseline_path, swinir_path, ema


def test_demo_uses_ema_and_does_not_invent_hr_for_lr(tmp_path):
    baseline_path, swinir_path, ema = make_checkpoints(tmp_path)
    engine = PhaseE4DemoEngine(
        baseline_path, swinir_path, device=torch.device("cpu"),
        expected_swinir_sha256=None,
    )
    assert torch.equal(engine.swinir.state_dict()["conv_last.bias"], ema["conv_last.bias"])

    lr_outputs = engine.process_image(Image.new("RGB", (64, 64), (80, 90, 100)))
    assert all(image.size == (256, 256) for image in lr_outputs[:4])
    assert lr_outputs[4] is None and lr_outputs[5] is None
    assert "**PSNR" not in lr_outputs[6]

    lr128_outputs = engine.process_image(Image.new("RGB", (128, 128), (80, 90, 100)))
    assert all(image.size == (512, 512) for image in lr128_outputs[:4])
    assert lr128_outputs[5] is None and "**PSNR" not in lr128_outputs[6]

    hr_outputs = engine.process_image(Image.new("RGB", (256, 256), (80, 90, 100)))
    assert hr_outputs[5].size == (256, 256)
    assert "**PSNR RGB, crop 4:**" in hr_outputs[6]

    webcam_outputs = engine.process_image(Image.new("RGB", (640, 480), (80, 90, 100)))
    assert all(image.size == (256, 256) for image in webcam_outputs[:4])
    assert webcam_outputs[5].size == (256, 256)
    assert "crop vuông ở giữa (480×480)" in webcam_outputs[6]
    assert "**PSNR RGB, crop 4:**" in webcam_outputs[6]

    with pytest.raises(ValueError, match="crop/căn chỉnh"):
        engine.process_image(Image.new("RGB", (320, 240)))


def test_demo_rejects_missing_ema(tmp_path):
    baseline_path, swinir_path, _ = make_checkpoints(tmp_path, with_ema=False)
    with pytest.raises(ValueError, match="ema_state_dict"):
        PhaseE4DemoEngine(
            baseline_path, swinir_path, device=torch.device("cpu"),
            expected_swinir_sha256=None,
        )


def test_web_upload_uses_only_selected_model_and_preserves_aspect_ratio(tmp_path):
    baseline_path, swinir_path, _ = make_checkpoints(tmp_path)
    engine = PhaseE4DemoEngine(
        baseline_path, swinir_path, device=torch.device("cpu"), expected_swinir_sha256=None,
    )
    engine.baseline = Mock(side_effect=lambda batch: batch.repeat_interleave(4, -2).repeat_interleave(4, -1))
    engine.swinir = Mock(side_effect=AssertionError("Unselected model ran"))
    picture = Image.new("RGB", (60, 96), (64, 128, 192))

    result, model_input = engine.restore_upload(picture, "residual_small")

    engine.baseline.assert_called_once()
    assert model_input.size == picture.size and model_input.tobytes() == picture.tobytes()
    assert result.size == (240, 384)
    assert result.getpixel((0, 0)) == (64, 128, 192)


def test_swinir_ft_option_runs_whole_image_upscale_and_face_pass():
    engine = Mock()
    image = Image.new("RGB", (440, 648))
    realesrgan = Mock(available=True)
    realesrgan.upscale.side_effect = lambda source: source.resize((1760, 2592))
    codeformer = Mock(available=True)
    codeformer.enhance.side_effect = lambda source, base: base.copy()

    result, note = restore_for_demo(engine, image, HYBRID_OPTION, realesrgan, codeformer)

    engine.restore_upload.assert_not_called()
    assert realesrgan.upscale.call_args.args[0].size == image.size
    assert codeformer.enhance.call_args.args[0].size == image.size
    assert result.size == (695, 1024)
    assert note == ""

    codeformer.enhance.side_effect = lambda source, base, *, fidelity=None: base.copy()
    result, note = restore_for_demo(engine, image, HYBRID_OPTION, realesrgan, codeformer, fidelity=0.35)
    assert codeformer.enhance.call_args.kwargs == {"fidelity": 0.35}
    assert result.size == (695, 1024) and note == ""

    codeformer.enhance.side_effect = None
    codeformer.enhance.return_value = None
    result, note = restore_for_demo(engine, image, HYBRID_OPTION, realesrgan, codeformer)
    assert result.size == (695, 1024) and "Chưa tìm được mặt" in note

    realesrgan.available = False
    with pytest.raises(ValueError, match="Chưa có trọng số Real-ESRGAN"):
        restore_for_demo(engine, image, HYBRID_OPTION, realesrgan, codeformer)
    engine.restore_upload.assert_not_called()


def test_realesrgan_tiles_cover_odd_dimensions_without_shifting(tmp_path, monkeypatch):
    upscaler = RealESRGANUpscaler(tmp_path / "weights.pth", torch.device("cpu"))
    nearest_4x = lambda x: x.repeat_interleave(4, -2).repeat_interleave(4, -1)
    monkeypatch.setattr(upscaler, "_get_model", lambda: nearest_4x)
    pixels = np.random.default_rng(42).integers(0, 256, (207, 231, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)

    expected = image.resize((924, 828), Image.Resampling.NEAREST)
    assert upscaler.upscale(image).tobytes() == expected.tobytes()


def test_demo_loads_finetune_ema_and_compares_native_lr(tmp_path):
    baseline_path, swinir_path, _ = make_checkpoints(tmp_path)
    ft_path = tmp_path / "finetune.pt"
    payload = torch.load(swinir_path, map_location="cpu", weights_only=False)
    payload["step"] = 5000
    payload["ema_state_dict"]["conv_last.bias"] += 0.2
    torch.save(payload, ft_path)
    engine = PhaseE4DemoEngine(
        baseline_path, swinir_path, device=torch.device("cpu"),
        expected_swinir_sha256=None,
        finetune_checkpoint=ft_path, expected_finetune_sha256=None,
    )
    assert torch.equal(
        engine.finetune.state_dict()["conv_last.bias"],
        payload["ema_state_dict"]["conv_last.bias"],
    )
    output = engine.process_image(Image.new("RGB", (128, 128), (80, 90, 100)))
    assert all(image.size == (512, 512) for image in output[:5])
    assert output[5] is None and "**PSNR" not in output[6]

    del payload["ema_state_dict"]
    torch.save(payload, ft_path)
    with pytest.raises(ValueError, match="ema_state_dict"):
        PhaseE4DemoEngine(
            baseline_path, swinir_path, device=torch.device("cpu"),
            expected_swinir_sha256=None,
            finetune_checkpoint=ft_path, expected_finetune_sha256=None,
        )
