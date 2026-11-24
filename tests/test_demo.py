"""Tests for demo.app preprocessing, checkpoint validation, inference modes, and UI config."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn

from demo.app import (
    HF_BN_PER_IMAGE,
    HF_BN_SAVED,
    MODE_HR_REF,
    MODE_REAL_LR,
    CheckpointValidationError,
    FaceSRDemoEngine,
    InputValidationError,
    LoadedCheckpointInfo,
    build_app,
    load_verified_model,
    preprocess_input_image,
)
from face_sr.degradation import to_model_tensor_11
from face_sr.metrics import psnr_rgb, ssim_rgb


class _RecordingMockSR(nn.Module):
    """Lightweight mock model verifying identical LR inputs and optional BN behavior."""

    def __init__(self, fill_bias: float = 0.0, with_bn: bool = False):
        super().__init__()
        self.fill_bias = fill_bias
        self.with_bn = with_bn
        self.bn = nn.BatchNorm2d(3, affine=False) if with_bn else None
        if self.bn is not None:
            self.bn.running_mean.fill_(10.0)
            self.bn.running_var.fill_(25.0)
        self.seen_inputs: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_inputs.append(x.detach().cpu().clone())
        if self.bn is not None:
            x = self.bn(x)
        up = torch.nn.functional.interpolate(
            x, size=(512, 512), mode="bicubic", align_corners=False
        )
        return (up + self.fill_bias).clamp(-1.0, 1.0)


class DemoTests(unittest.TestCase):
    def _dummy_engine(self) -> tuple[FaceSRDemoEngine, dict[str, _RecordingMockSR]]:
        device = torch.device("cpu")
        models: dict[str, nn.Module] = {
            "sparnet": _RecordingMockSR(fill_bias=0.05),
            "hifacegan": _RecordingMockSR(fill_bias=0.0, with_bn=True),
            "psfrgan": _RecordingMockSR(fill_bias=0.02),
        }
        for model in models.values():
            model.eval()
        infos = {
            key: LoadedCheckpointInfo(
                model_key=key,
                display_name={"sparnet": "SPARNet-x4", "hifacegan": "HiFaceGAN-x4", "psfrgan": "PSFRGAN-x4"}[key],
                path=Path(f"runs/checkpoints/track_b/{key}_best.pt"),
                sha256="a" * 64,
                step_label="B3 adaptation step 21,000",
                weight_type="raw (model_state)",
                architecture=key,
            )
            for key in models
        }
        return (
            FaceSRDemoEngine(track="track_b", device=device, models=models, checkpoints=infos),
            models,  # type: ignore[return-value]
        )

    def test_preprocess_validation_and_crop_resize_notes(self) -> None:
        with self.assertRaises(InputValidationError):
            preprocess_input_image(None, MODE_REAL_LR)

        with self.assertRaises(InputValidationError):
            preprocess_input_image(Image.new("RGB", (63, 128)), MODE_REAL_LR)

        with self.assertRaises(InputValidationError):
            preprocess_input_image(Image.new("RGB", (640, 480)), MODE_HR_REF)

        exact_lr = preprocess_input_image(Image.new("RGB", (128, 128)), MODE_REAL_LR)
        self.assertEqual(exact_lr.final_size, (128, 128))
        self.assertIn("Giữ nguyên 128×128", exact_lr.note)

        webcam_lr = preprocess_input_image(Image.new("RGB", (640, 480)), MODE_REAL_LR)
        self.assertEqual(webcam_lr.original_size, (640, 480))
        self.assertEqual(webcam_lr.cropped_size, (480, 480))
        self.assertEqual(webcam_lr.final_size, (128, 128))
        self.assertIn("640×480 -> 480×480", webcam_lr.note)

        wide_hr = preprocess_input_image(Image.new("RGB", (1280, 720)), MODE_HR_REF)
        self.assertEqual(wide_hr.original_size, (1280, 720))
        self.assertEqual(wide_hr.cropped_size, (720, 720))
        self.assertEqual(wide_hr.final_size, (512, 512))
        self.assertIn("512×512", wide_hr.note)

    def test_real_lr_mode_disables_hr_and_metrics(self) -> None:
        engine, mocks = self._dummy_engine()
        img = Image.new("RGB", (128, 128), (110, 130, 150))
        res = engine.run_inference(
            img,
            mode=MODE_REAL_LR,
            selected_models=["sparnet", "hifacegan", "psfrgan"],
            hifacegan_bn_mode=HF_BN_SAVED,
        )
        self.assertIsNone(res.hr_image)
        self.assertEqual(res.lr_image.size, (128, 128))
        self.assertEqual(res.outputs["psfrgan"].size, (512, 512))
        expected_lr = to_model_tensor_11(res.lr_image)
        for model in mocks.values():
            self.assertTrue(torch.equal(model.seen_inputs[0][0], expected_lr))
        for row in res.metrics_rows:
            self.assertEqual(row[1], "N/A (LR thật)")
            self.assertEqual(row[2], "N/A (LR thật)")

    def test_hr_reference_mode_shares_single_lr_and_matches_metrics(self) -> None:
        engine, mocks = self._dummy_engine()
        arr = torch.linspace(0, 255, steps=512 * 512 * 3, dtype=torch.uint8).reshape(512, 512, 3)
        hr_img = Image.fromarray(arr.numpy(), mode="RGB")

        res = engine.run_inference(
            hr_img,
            mode=MODE_HR_REF,
            selected_models=["sparnet", "psfrgan"],
            degradation_key="medium",
            degradation_seed=40201,
        )
        self.assertIsNotNone(res.hr_image)
        expected_lr = to_model_tensor_11(res.lr_image)
        self.assertTrue(torch.equal(mocks["sparnet"].seen_inputs[0][0], expected_lr))
        self.assertTrue(torch.equal(mocks["psfrgan"].seen_inputs[0][0], expected_lr))
        self.assertEqual(len(mocks["hifacegan"].seen_inputs), 0)

        hr_01 = ((to_model_tensor_11(res.hr_image) + 1.0) / 2.0).clamp(0.0, 1.0)
        psfr_01 = ((to_model_tensor_11(res.outputs["psfrgan"]) + 1.0) / 2.0).clamp(0.0, 1.0)
        expected_psnr = psnr_rgb(psfr_01, hr_01, crop=4)
        expected_ssim = ssim_rgb(psfr_01, hr_01, crop=4)
        psfr_row = [r for r in res.metrics_rows if r[0] == "PSFRGAN-x4"][0]
        self.assertAlmostEqual(float(psfr_row[1]), expected_psnr, places=1)
        self.assertAlmostEqual(float(psfr_row[2]), expected_ssim, places=2)

    def test_hifacegan_per_image_bn_preserves_running_stats(self) -> None:
        engine, mocks = self._dummy_engine()
        hf_mock = mocks["hifacegan"]
        assert hf_mock.bn is not None
        mean_before = hf_mock.bn.running_mean.clone()
        var_before = hf_mock.bn.running_var.clone()

        grad_img = Image.new("RGB", (128, 128), (128, 128, 128))
        out_saved = engine.run_inference(
            grad_img, mode=MODE_REAL_LR, selected_models=["hifacegan"], hifacegan_bn_mode=HF_BN_SAVED
        )
        out_per_img = engine.run_inference(
            grad_img, mode=MODE_REAL_LR, selected_models=["hifacegan"], hifacegan_bn_mode=HF_BN_PER_IMAGE
        )
        self.assertTrue(torch.equal(hf_mock.bn.running_mean, mean_before))
        self.assertTrue(torch.equal(hf_mock.bn.running_var, var_before))
        self.assertNotEqual(list(out_saved.outputs["hifacegan"].getdata())[0], list(out_per_img.outputs["hifacegan"].getdata())[0])

    def test_visual_reference_keeps_images_without_scoring(self) -> None:
        engine, _ = self._dummy_engine()
        image = Image.new("RGB", (512, 512), (110, 130, 150))

        with patch("demo.app.evaluate_sample") as score:
            result = engine.run_inference(
                image,
                mode=MODE_HR_REF,
                selected_models=["sparnet"],
                degradation_key="clean",
                include_metrics=False,
            )

        score.assert_not_called()
        self.assertEqual(result.metrics_rows, [])
        self.assertEqual(result.hr_image.size, (512, 512))
        self.assertEqual(set(result.outputs), {"bicubic", "sparnet"})

    def test_checkpoint_validation_errors(self) -> None:
        device = torch.device("cpu")
        with self.assertRaises(CheckpointValidationError):
            load_verified_model("sparnet", Path("runs/does_not_exist.pt"), device=device)

        with tempfile.TemporaryDirectory() as tmp:
            bad_identity = Path(tmp) / "wrong_arch.pt"
            torch.save({"identity": {"model": "SPARNet-x4-L1"}, "model_state": {}}, bad_identity)
            with self.assertRaises(CheckpointValidationError):
                load_verified_model("hifacegan", bad_identity, device=device)

            ema_ckpt = Path(tmp) / "ema.pt"
            torch.save(
                {"identity": {"model": "SPARNet-x4-L1"}, "model_state": {}, "has_ema": True},
                ema_ckpt,
            )
            with self.assertRaises(CheckpointValidationError):
                load_verified_model("sparnet", ema_ckpt, device=device)

            bad_sha = Path(tmp) / "bad_sha.pt"
            torch.save({"identity": {"model": "SPARNet-x4-L1"}, "model_state": {}}, bad_sha)
            with self.assertRaises(CheckpointValidationError):
                load_verified_model("sparnet", bad_sha, device=device, expected_sha256="0" * 64)

    def test_gradio_ui_has_empty_input_and_required_sources(self) -> None:
        engine, _ = self._dummy_engine()
        app = build_app(engine)
        cfg = app.get_config_file()
        image_components = [
            comp["props"]
            for comp in cfg.get("components", [])
            if comp.get("type") == "image"
        ]
        input_props = [p for p in image_components if "sources" in p and p.get("label", "").startswith("Ảnh đầu vào")]
        self.assertEqual(len(input_props), 1)
        self.assertIsNone(input_props[0].get("value"))
        self.assertEqual(input_props[0]["sources"], ["upload", "webcam", "clipboard"])
        self.assertFalse(any(comp["type"] == "dataframe" for comp in cfg["components"]))


if __name__ == "__main__":
    unittest.main()
