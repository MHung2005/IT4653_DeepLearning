"""Unit tests for tools/evaluate_real_lr_faces.py logic."""

from pathlib import Path
import pytest
from PIL import Image
import torch

from tools.evaluate_real_lr_faces import (
    evaluate_real_faces,
    load_model_ema,
)


def test_load_model_ema_step_mismatch(tmp_path):
    ckpt_path = tmp_path / "mock.pt"
    torch.save(
        {
            "step": 2000,
            "ema_state_dict": {},
            "model_state_dict": {},
        },
        ckpt_path,
    )
    with pytest.raises(ValueError, match="step mismatch"):
        load_model_ema(
            checkpoint_path=ckpt_path,
            config_path=Path("configs/face_swinir.yaml"),
            device=torch.device("cpu"),
            expected_step=5000,
        )


def test_load_model_ema_missing_ema(tmp_path):
    ckpt_path = tmp_path / "mock_no_ema.pt"
    torch.save(
        {
            "step": 5000,
            "model_state_dict": {},
        },
        ckpt_path,
    )
    with pytest.raises(KeyError, match="has no 'ema_state_dict'"):
        load_model_ema(
            checkpoint_path=ckpt_path,
            config_path=Path("configs/face_swinir.yaml"),
            device=torch.device("cpu"),
            expected_step=5000,
        )


def test_evaluate_real_faces_rejects_non_64x64(tmp_path):
    img_path = tmp_path / "bad_res.png"
    Image.new("RGB", (128, 128), color="red").save(img_path)

    # Mock model
    class MockModel(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.interpolate(x, size=(256, 256), mode="nearest")

    models = [("Mock", MockModel(), {"step": 5000, "path": "mock.pt", "sha256": "123"})]

    with pytest.raises(ValueError, match="exact native 64x64 is required"):
        evaluate_real_faces(
            image_paths=[img_path],
            models=models,
            output_dir=tmp_path / "out",
            device=torch.device("cpu"),
        )
