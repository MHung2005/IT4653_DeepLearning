import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from face_sr.masked_source_pairs import MaskedFaceSourcePairs
from face_sr.metrics import LPIPSMetric, psnr_rgb, ssim_rgb
from face_sr.pairs import FacePairs
from face_sr.hifacegan import HiFaceGANX4
from face_sr.psfrgan import PSFRGANX4
from tools.evaluate import main as evaluate_main
from tools.make_comparison_grid import build_comparisons


class PipelineTests(unittest.TestCase):
    def test_split_boundary_and_normalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "recipe.json").write_text(json.dumps({"lr_size": 128, "hr_size": 512}))
            for split in ("train", "test"):
                for key, size in (("lr", 128), ("hr", 512)):
                    path = root / split / key / "face.png"
                    path.parent.mkdir(parents=True)
                    Image.new("RGB", (size, size), (0, 127, 255)).save(path)
            with (root / "pairs.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("source", "image_id", "split",
                                                            "lr_path", "hr_path"))
                writer.writeheader()
                for split in ("train", "test"):
                    writer.writerow({"source": "x", "image_id": split, "split": split,
                                     "lr_path": f"{split}/lr/face.png",
                                     "hr_path": f"{split}/hr/face.png"})
            dataset = FacePairs(root, "train")
            self.assertEqual(len(dataset), 1)
            sample = dataset[0]
            self.assertEqual(sample["id"], "x:train")
            self.assertEqual(tuple(sample["hr"].shape), (3, 512, 512))
            self.assertAlmostEqual(sample["lr"][0, 0, 0].item(), -1)
            self.assertAlmostEqual(sample["lr"][2, 0, 0].item(), 1)
            self.assertEqual(FacePairs(root, "test")[0]["id"], "x:test")

    def test_metrics_on_identical_images(self):
        image = torch.rand(3, 32, 32)
        self.assertEqual(psnr_rgb(image, image), float("inf"))
        self.assertAlmostEqual(ssim_rgb(image, image), 1.0, places=5)

    def test_hiface_adapter_uses_only_lr128(self):
        adapter = HiFaceGANX4(torch.nn.Identity())
        output = adapter(torch.zeros(1, 3, 128, 128))
        self.assertEqual(tuple(output.shape), (1, 3, 512, 512))
        with self.assertRaisesRegex(ValueError, "Expected LR"):
            adapter(torch.zeros(1, 3, 512, 512))

    def test_psfr_adapter_keeps_fpn_in_eval_and_checks_lr128(self):
        class DummyParseNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.BatchNorm2d(3)

            def forward(self, lr):
                b = lr.shape[0]
                logits = torch.zeros(b, 19, 512, 512, device=lr.device)
                logits[:, 1] = 1.0
                return logits, torch.zeros(b, 3, 512, 512, device=lr.device)

        class DummyGenerator(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Conv2d(22, 3, kernel_size=1)

            def forward(self, image, parsing):
                return self.proj(torch.cat((image, parsing), dim=1))

        adapter = PSFRGANX4(DummyParseNet(), DummyGenerator())
        self.assertFalse(adapter.parse_net.training)
        adapter.train()
        self.assertFalse(adapter.parse_net.training)
        self.assertTrue(adapter.generator.training)
        output = adapter(torch.zeros(1, 3, 128, 128))
        self.assertEqual(tuple(output.shape), (1, 3, 512, 512))
        with self.assertRaisesRegex(ValueError, "Expected LR"):
            adapter(torch.zeros(1, 3, 512, 512))

    def test_masked_source_pairs_split_and_shapes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            img_root = root / "images"
            masks_root = root / "masks"
            img_root.mkdir()
            masks_root.mkdir()
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("source", "image_id", "split", "relative_hr_path"),
                )
                writer.writeheader()
                for split, image_id in (("train", "0"), ("val", "1"), ("test", "2")):
                    rel_img = f"{split}_{image_id}.png"
                    Image.new("RGB", (512, 512), (64, 128, 192)).save(img_root / rel_img)
                    writer.writerow({
                        "source": "celebamask_hq",
                        "image_id": image_id,
                        "split": split,
                        "relative_hr_path": rel_img,
                    })
            masks_csv = masks_root / "masks.csv"
            with masks_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=("image_id", "split", "mask_path"))
                writer.writeheader()
                for split, image_id in (("train", "0"), ("val", "1")):
                    mask_rel = f"mask_{image_id}.png"
                    arr = np.full((512, 512), 18 if split == "val" else 1, dtype=np.uint8)
                    Image.fromarray(arr).save(masks_root / mask_rel)
                    writer.writerow({"image_id": image_id, "split": split, "mask_path": mask_rel})
            manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            mask_sha = hashlib.sha256(masks_csv.read_bytes()).hexdigest()
            sources = root / "sources.json"
            sources.write_text(json.dumps({"combined_manifest_sha256": manifest_sha}))
            (masks_root / "recipe.json").write_text(json.dumps({
                "source_manifest_sha256": manifest_sha,
                "mask_manifest_sha256": mask_sha,
            }))

            train_ds = MaskedFaceSourcePairs(manifest, sources, img_root, masks_root, "train")
            val_ds = MaskedFaceSourcePairs(manifest, sources, img_root, masks_root, "val")
            self.assertEqual(len(train_ds), 1)
            self.assertEqual(len(val_ds), 1)
            sample = val_ds[0]
            self.assertEqual(sample["id"], "celebamask_hq:1")
            self.assertEqual(tuple(sample["lr"].shape), (3, 128, 128))
            self.assertEqual(tuple(sample["hr"].shape), (3, 512, 512))
            self.assertEqual(tuple(sample["mask"].shape), (512, 512))
            self.assertEqual(sample["mask"].dtype, torch.int64)
            self.assertEqual(int(sample["mask"].min()), 18)
            self.assertEqual(int(sample["mask"].max()), 18)
            with self.assertRaisesRegex(ValueError, "restricted to train/val"):
                MaskedFaceSourcePairs(manifest, sources, img_root, masks_root, "test")

    def test_evaluate_with_lpips_and_sample_ids_and_grid(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pairs_dir = root / "pairs"
            (pairs_dir / "recipe.json").parent.mkdir(parents=True)
            (pairs_dir / "recipe.json").write_text(json.dumps({"lr_size": 128, "hr_size": 512}))
            with (pairs_dir / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("source", "image_id", "split", "lr_path", "hr_path"),
                )
                writer.writeheader()
                for idx, color in (("10", (10, 20, 30)), ("20", (200, 150, 100))):
                    lr_rel = f"test/lr/celebamask_hq__{idx}.png"
                    hr_rel = f"test/hr/celebamask_hq__{idx}.png"
                    for rel, size in ((lr_rel, 128), (hr_rel, 512)):
                        path = pairs_dir / rel
                        path.parent.mkdir(parents=True, exist_ok=True)
                        Image.new("RGB", (size, size), color).save(path)
                    writer.writerow({
                        "source": "celebamask_hq",
                        "image_id": idx,
                        "split": "test",
                        "lr_path": lr_rel,
                        "hr_path": hr_rel,
                    })

            sample_ids_path = root / "vis_ids.json"
            sample_ids_path.write_text(json.dumps({"ids": ["celebamask_hq:20"]}))

            def fake_lpips(pred_11, target_11):
                self.assertEqual(tuple(pred_11.shape), (1, 3, 512, 512))
                self.assertGreaterEqual(float(pred_11.min()), -1.0001)
                self.assertLessEqual(float(pred_11.max()), 1.0001)
                return torch.mean((pred_11 - target_11).abs()).view(1, 1, 1, 1)

            stub_metric = LPIPSMetric(
                fake_lpips,
                "cpu",
                {"library": "lpips", "net": "alex", "version": "0.1", "crop_border": 0},
            )

            out_csv = root / "eval/bicubic.csv"
            samples_dir = root / "samples/bicubic"
            argv = [
                "evaluate",
                "--pairs", str(pairs_dir),
                "--split", "test",
                "--method", "bicubic",
                "--output", str(out_csv),
                "--samples-dir", str(samples_dir),
                "--sample-ids", str(sample_ids_path),
                "--lpips",
            ]
            with patch("tools.evaluate.make_lpips_metric", return_value=stub_metric):
                with patch.object(sys, "argv", argv):
                    evaluate_main()

            summary = json.loads(out_csv.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(summary["count"], 2)
            self.assertIn("lpips_mean", summary)
            self.assertIn("inference_ms_mean", summary)
            self.assertIsNone(summary["peak_vram_gb"])
            self.assertFalse((samples_dir / "celebamask_hq__10.png").exists())
            self.assertTrue((samples_dir / "celebamask_hq__20.png").is_file())

            # Duplicate sample PNGs for the 4 method columns to verify comparison grid generation.
            for method in ("sparnet", "hifacegan", "psfrgan"):
                mdir = root / f"samples/{method}"
                mdir.mkdir(parents=True)
                Image.new("RGB", (512, 512), (100, 100, 100)).save(
                    mdir / "celebamask_hq__20.png"
                )
            grid_dir = root / "comparisons"
            manifest = build_comparisons(
                pairs=pairs_dir,
                split="test",
                ids_path=sample_ids_path,
                sample_dirs={
                    "bicubic": samples_dir,
                    "sparnet": root / "samples/sparnet",
                    "hifacegan": root / "samples/hifacegan",
                    "psfrgan": root / "samples/psfrgan",
                },
                metric_csvs={"bicubic": out_csv},
                output_dir=grid_dir,
            )
            self.assertEqual(len(manifest), 1)
            with Image.open(grid_dir / manifest[0]["file"]) as grid_im:
                self.assertEqual(grid_im.size, (3144, 646))


if __name__ == "__main__":
    unittest.main()
