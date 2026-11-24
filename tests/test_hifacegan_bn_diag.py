"""Unit tests for local HiFaceGAN BatchNorm diagnostic and recalibration CLI helpers."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from tools.diagnose_hifacegan_bn import evaluate_val256_modes, recalibrate_hifacegan_bn


class _MockBNGenerator(nn.Module):
    """Lightweight generator with BatchNorm2d(affine=False) + non-BN Conv layer."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(3, affine=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            for ch in range(3):
                self.conv.weight[ch, ch, 1, 1] = 1.0
            self.conv.bias.zero_()
            self.bn.running_mean.fill_(5.0)
            self.bn.running_var.fill_(9.0)

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        up = nn.functional.interpolate(lr, size=(512, 512), mode="bicubic", align_corners=False)
        return self.bn(self.conv(up)).clamp(-1.0, 1.0)


class _DummyRecalDataset(Dataset):
    def __init__(self, count: int = 4) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> dict:
        val = -0.6 + 0.3 * idx
        lr = torch.full((3, 128, 128), val, dtype=torch.float32)
        return {"lr": lr, "tier": "medium"}


def _write_pair(root: Path, tier: str, sid: str) -> None:
    tier_dir = root / tier
    lr_dir = tier_dir / "val" / "lr"
    hr_dir = tier_dir / "val" / "hr"
    lr_dir.mkdir(parents=True, exist_ok=True)
    hr_dir.mkdir(parents=True, exist_ok=True)

    # Dark top half + brighter bottom half so both dark<0.2 metrics and normal pixels exist.
    hr_arr = np.full((512, 512, 3), 24, dtype=np.uint8)
    hr_arr[256:, :, :] = 160
    lr_arr = np.full((128, 128, 3), 24, dtype=np.uint8)
    lr_arr[64:, :, :] = 160
    lr_rel = f"val/lr/{sid}.png"
    hr_rel = f"val/hr/{sid}.png"
    Image.fromarray(lr_arr, mode="RGB").save(tier_dir / lr_rel)
    Image.fromarray(hr_arr, mode="RGB").save(tier_dir / hr_rel)
    (tier_dir / "recipe.json").write_text(json.dumps({"lr_size": 128, "hr_size": 512}), encoding="utf-8")
    source, image_id = sid.split("__", 1)
    (tier_dir / "pairs.csv").write_text(
        "split,source,image_id,lr_path,hr_path\n"
        f"val,{source},{image_id},{lr_rel},{hr_rel}\n",
        encoding="utf-8",
    )


class HiFaceGANBNDiagnosticTests(unittest.TestCase):
    def test_recalibrate_updates_only_bn_buffers(self) -> None:
        model = _MockBNGenerator().eval()
        conv_w_before = model.conv.weight.detach().clone()
        conv_b_before = model.conv.bias.detach().clone()
        mean_before = model.bn.running_mean.detach().clone()

        loader = DataLoader(_DummyRecalDataset(count=4), batch_size=2, shuffle=False)
        res = recalibrate_hifacegan_bn(model, loader, torch.device("cpu"))

        self.assertEqual(res["bn_layers_updated"], 1)
        self.assertEqual(res["non_bn_weights_or_buffers_changed"], 0)
        self.assertGreater(res["bn_buffers_changed"], 0)
        self.assertTrue(torch.equal(model.conv.weight, conv_w_before))
        self.assertTrue(torch.equal(model.conv.bias, conv_b_before))
        self.assertFalse(torch.equal(model.bn.running_mean, mean_before))
        self.assertFalse(model.training)
        self.assertFalse(model.bn.training)

    def test_evaluate_val256_modes_preserves_state_and_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bench_root = tmp_path / "benchmarks"
            for tier in ("val256_mild", "val256_medium", "val256_severe"):
                _write_pair(bench_root, tier, "celebamask_hq__1000")

            mock_model = _MockBNGenerator()
            ckpt_path = tmp_path / "hifacegan_best.pt"
            torch.save(
                {
                    "architecture": "hifacegan",
                    "adaptation_step": 25000,
                    "identity": {"model": "HiFaceGAN-x4-L1", "model_args": {"ngf": 48}},
                    "model_state": mock_model.state_dict(),
                },
                ckpt_path,
            )
            out_json = tmp_path / "report.json"

            report = evaluate_val256_modes(
                benchmarks_root=bench_root,
                checkpoint_path=ckpt_path,
                output_path=out_json,
                device="cpu",
                enable_lpips=False,
                workers=0,
                expected_count=1,
                model_factory=lambda **_: _MockBNGenerator(),
            )

            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            for key in ("bicubic", "hifacegan_25k_saved_bn", "hifacegan_25k_per_image_bn"):
                self.assertIn(key, loaded["val256_results"])
                macro = loaded["val256_results"][key]["macro_mean"]
                self.assertIsNotNone(macro["psnr_rgb_mean"])
                self.assertIsNotNone(macro["ssim_rgb_mean"])
                self.assertIsNotNone(macro["dark_lt02_abs_dy_255_mean"])
                self.assertIsNotNone(macro["dark_lt02_dy_255_mean"])

            delta = report["delta_per_image_bn_minus_saved_bn"]["macro_mean"]
            self.assertGreater(delta["psnr_rgb_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
