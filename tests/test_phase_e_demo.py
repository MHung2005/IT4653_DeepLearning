"""Checks for the frozen FaceSwinIR demo's checkpoint and input handling."""

from PIL import Image
import pytest
import torch

from demo.phase_e_app import PhaseE4DemoEngine
from face_sr.config import load_config
from face_sr.models.registry import build_model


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
