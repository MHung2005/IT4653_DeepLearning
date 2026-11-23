import csv
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from face_sr.evaluation import evaluate_sample
from face_sr.hifacegan import per_image_batchnorm
from face_sr.metrics import LPIPSMetric, dark_brightness_metrics
from tools.b2_zero_shot_val import evaluate_single_val_tier
from tools.b4_final_test_eval import evaluate_single_test_tier


class EvaluationTests(unittest.TestCase):
    def test_track_b_val_and_test_have_the_same_metric_protocol(self):
        lr = torch.full((3, 128, 128), -0.5)
        hr = torch.zeros(3, 512, 512)
        hr[:, :4, :] = 1.0
        pairs = [{"id": "synthetic:0", "lr": lr, "hr": hr}]
        lpips = LPIPSMetric(lambda pred, target: (pred - target).abs().mean(), "cpu", {})

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            args = dict(
                bench_dir=directory, method="bicubic", model=None, lpips_metric=lpips,
                device=torch.device("cpu"), expected_count=1, workers=0,
            )
            with patch("tools.b2_zero_shot_val.FacePairs", return_value=pairs) as val_pairs:
                val, rows = evaluate_single_val_tier(
                    tier_name="val256_mild", output_csv=directory / "val.csv",
                    vis_samples_dir=None, vis_ids=set(), **args,
                )
                self.assertEqual(val_pairs.call_args.kwargs["split"], "val")
            test_csv = directory / "test.csv"
            with patch("tools.b4_final_test_eval.FacePairs", return_value=pairs) as test_pairs:
                test = evaluate_single_test_tier(
                    tier_name="test_mild", output_csv=test_csv, **args,
                )
                self.assertEqual(test_pairs.call_args.kwargs["split"], "test")
            self.assertEqual(rows[0]["id"], "synthetic:0")
            with test_csv.open(newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["id"], rows[0]["id"])
            for metric in ("psnr_rgb", "ssim_rgb", "lpips"):
                self.assertEqual(val[f"{metric}_mean"], test[f"{metric}_mean"])
                self.assertAlmostEqual(float(row[metric]), rows[0][metric], places=6)
            # Remove the HR border error for PSNR only. Pillow rounds the
            # Bicubic input to 64/255 before interpolation.
            self.assertAlmostEqual(val["psnr_rgb_mean"], -20 * math.log10(0.5 - 64 / 255), places=4)
            self.assertGreater(val["lpips_mean"], (0.5 - 64 / 255) * 2)

    def test_perfect_match_policy_and_nonfinite_prediction(self):
        image = torch.zeros(3, 32, 32)
        kwargs = dict(model=nn.Identity(), device=torch.device("cpu"), sample_id="example")
        with torch.inference_mode():
            with self.assertRaisesRegex(FloatingPointError, "example.*psnr"):
                evaluate_sample(image, image, **kwargs)
            result = evaluate_sample(image, image, allow_perfect_psnr=True, **kwargs)
            self.assertEqual(result.metrics["psnr_rgb"], float("inf"))
            self.assertNotIn("lpips", result.metrics)
            with self.assertRaisesRegex(FloatingPointError, "example.*prediction"):
                evaluate_sample(image + float("nan"), image, **kwargs)

    def test_dark_brightness_masks_and_empty_threshold(self):
        target = torch.tensor([[0.0, 0.125, 0.5, 0.75]]).repeat(3, 1, 1)
        prediction = torch.tensor([[0.125, 0.0, 0.5, 0.75]]).repeat(3, 1, 1)
        metrics = dark_brightness_metrics(prediction, target)
        self.assertEqual(metrics["dark_lt02_frac"], 0.5)
        self.assertAlmostEqual(metrics["dark_lt02_dy"], 0.0)
        self.assertAlmostEqual(metrics["dark_lt02_abs_dy"], 0.125)
        self.assertAlmostEqual(metrics["dark_p20_dy"], 0.125)
        empty = dark_brightness_metrics(prediction, torch.ones_like(target))
        self.assertTrue(math.isnan(empty["dark_lt02_dy"]))
        self.assertEqual(empty["dark_lt02_frac"], 0.0)


class HiFaceGANBatchNormTests(unittest.TestCase):
    def test_per_image_normalization_preserves_eval_mode_and_state(self):
        model = nn.Sequential(nn.BatchNorm2d(3), nn.Dropout2d(p=1.0)).eval()
        clone = deepcopy(model)
        clone[0].train()
        image = torch.linspace(-1.0, 2.0, 3 * 8 * 8).reshape(1, 3, 8, 8)
        state = deepcopy(model.state_dict())
        self.assertNotIn("forward", vars(model[0]))

        with torch.inference_mode():
            saved_stats = model(image)
            expected = clone(image)
            with self.assertRaisesRegex(ValueError, "batch size 1"):
                with per_image_batchnorm(model):
                    torch.testing.assert_close(model(image), expected, rtol=0, atol=0)
                    self.assertFalse(any(module.training for module in model.modules()))
                    self.assertFalse(torch.allclose(model(image), saved_stats))
                    model(image.repeat(2, 1, 1, 1))
            torch.testing.assert_close(model(image), saved_stats, rtol=0, atol=0)

        self.assertNotIn("forward", vars(model[0]))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "eval mode"):
            with per_image_batchnorm(model.train()):
                self.fail("Train mode should be rejected")


if __name__ == "__main__":
    unittest.main()
