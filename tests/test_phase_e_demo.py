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
    assert lr_outputs[4] is None and "**PSNR" not in lr_outputs[5]

    hr_outputs = engine.process_image(Image.new("RGB", (256, 256), (80, 90, 100)))
    assert hr_outputs[4].size == (256, 256)
    assert "**PSNR RGB, crop 4:**" in hr_outputs[5]

    with pytest.raises(ValueError, match="crop/căn chỉnh"):
        engine.process_image(Image.new("RGB", (320, 240)))


def test_demo_rejects_missing_ema(tmp_path):
    baseline_path, swinir_path, _ = make_checkpoints(tmp_path, with_ema=False)
    with pytest.raises(ValueError, match="ema_state_dict"):
        PhaseE4DemoEngine(
            baseline_path, swinir_path, device=torch.device("cpu"),
            expected_swinir_sha256=None,
        )
