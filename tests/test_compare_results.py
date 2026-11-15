import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.compare_results import compare, main as compare_main


class CompareResultsTests(unittest.TestCase):
    def test_paired_alignment_and_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {}
            for name, rows in {
                "bicubic": [("a", 20, 0.5), ("b", 30, 0.7)],
                "sparnet": [("b", 32, 0.8), ("a", 22, 0.6)],
            }.items():
                path = root / f"{name}.csv"
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("id", "psnr_rgb", "ssim_rgb"))
                    writer.writerows(rows)
                files[name] = path
            result = compare(files, repeats=100, seed=1)
            self.assertEqual(result["count"], 2)
            self.assertEqual(result["methods"]["sparnet"]["psnr_rgb_delta_vs_bicubic"], 2)
            files["sparnet"].write_text("id,psnr_rgb,ssim_rgb\na,22,0.6\nc,32,0.8\n")
            with self.assertRaisesRegex(ValueError, "different IDs"):
                compare(files, repeats=100)

    def test_rejects_nonfinite_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bicubic = root / "bicubic.csv"
            broken = root / "broken.csv"
            bicubic.write_text("id,psnr_rgb,ssim_rgb\na,20,0.5\n")
            broken.write_text("id,psnr_rgb,ssim_rgb\na,nan,0.5\n")
            with self.assertRaisesRegex(ValueError, "Non-finite psnr_rgb"):
                compare({"bicubic": bicubic, "hifacegan": broken}, repeats=100)

    def test_cli_supports_psfrgan_with_other_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, psnr, ssim in (
                ("bicubic", 30.0, 0.8),
                ("sparnet", 29.0, 0.81),
                ("hifacegan", 20.0, 0.75),
                ("psfrgan", 28.5, 0.79),
            ):
                (root / f"{name}.csv").write_text(
                    f"id,psnr_rgb,ssim_rgb\na,{psnr},{ssim}\nb,{psnr + 1},{ssim + 0.02}\n",
                    encoding="utf-8",
                )
            output = root / "comparison.json"
            argv = [
                "compare_results",
                "--bicubic", str(root / "bicubic.csv"),
                "--sparnet", str(root / "sparnet.csv"),
                "--hifacegan", str(root / "hifacegan.csv"),
                "--psfrgan", str(root / "psfrgan.csv"),
                "--output", str(output),
                "--repeats", "100",
            ]
            with patch.object(sys, "argv", argv):
                compare_main()
            summary = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(set(summary["methods"]), {"bicubic", "sparnet", "hifacegan", "psfrgan"})
            self.assertAlmostEqual(summary["methods"]["psfrgan"]["psnr_rgb_delta_vs_bicubic"], -1.5)

    def test_compare_supports_lpips_when_present_in_all_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bicubic = root / "bicubic.csv"
            psfrgan = root / "psfrgan.csv"
            bicubic.write_text(
                "id,psnr_rgb,ssim_rgb,lpips\na,30.0,0.8,0.20\nb,31.0,0.85,0.18\n",
                encoding="utf-8",
            )
            psfrgan.write_text(
                "id,psnr_rgb,ssim_rgb,lpips\na,32.0,0.86,0.12\nb,33.0,0.89,0.10\n",
                encoding="utf-8",
            )
            result = compare({"bicubic": bicubic, "psfrgan": psfrgan}, repeats=100, seed=1)
            self.assertEqual(result["metrics"], ["psnr_rgb", "ssim_rgb", "lpips"])
            self.assertAlmostEqual(result["methods"]["psfrgan"]["lpips_mean"], 0.11)
            self.assertAlmostEqual(result["methods"]["psfrgan"]["lpips_delta_vs_bicubic"], -0.08)

            broken = root / "broken.csv"
            broken.write_text("id,psnr_rgb,ssim_rgb,lpips\na,32.0,0.86,nan\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Non-finite lpips"):
                compare({"bicubic": bicubic, "psfrgan": broken}, repeats=100)


if __name__ == "__main__":
    unittest.main()
