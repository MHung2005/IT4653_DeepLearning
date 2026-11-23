import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from face_sr.metrics import LPIPSMetric
from tools.b1_calibration_and_profile import sha256_file
from tools.b2_zero_shot_val import (
    DEFAULT_EXPECTED_COUNT,
    VAL_TIERS,
    build_candidate_registry,
    compile_b2_report,
    estimate_b3_cost,
    evaluate_method_zero_shot,
    evaluate_single_val_tier,
    register_candidate_checkpoint,
    select_deterministic_val_vis_ids,
    summarize_three_tiers,
    verify_val_only_benchmarks,
)
from tools.build_track_b_pairs import BENCHMARK_SEEDS, build_benchmark_from_json


def _write_synthetic_val_source(root: Path, count: int = 4) -> tuple[Path, Path, Path, Path]:
    source_root = root / "source_imgs"
    source_root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.csv"
    sources_json = root / "sources.json"
    val_json = root / "val_subset.json"

    ids: list[str] = []
    manifest_rows: list[dict[str, str]] = []
    for idx in range(count):
        image_id = str(9000 + idx)
        canonical_id = f"celebamask_hq:{image_id}"
        ids.append(canonical_id)
        img_path = source_root / f"{image_id}.png"
        rng = np.random.default_rng(100 + idx)
        arr = rng.integers(20, 235, size=(512, 512, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_path, format="PNG")
        manifest_rows.append(
            {
                "source": "celebamask_hq",
                "image_id": image_id,
                "split": "val",
                "relative_hr_path": f"{image_id}.png",
                "width": "512",
                "height": "512",
                "sha256": sha256_file(img_path),
            }
        )

    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("source", "image_id", "split", "relative_hr_path", "width", "height", "sha256"),
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    sources_json.write_text(
        json.dumps(
            {
                "combined_manifest_sha256": sha256_file(manifest_path),
                "roots": {"celebamask_hq": str(source_root)},
            }
        ),
        encoding="utf-8",
    )
    val_json.write_text(
        json.dumps(
            {
                "manifest_sha256": sha256_file(manifest_path),
                "split": "val",
                "count": count,
                "ids": ids,
            }
        ),
        encoding="utf-8",
    )
    return manifest_path, sources_json, source_root, val_json


def _build_three_frozen_val_tiers(root: Path, count: int = 4) -> tuple[Path, Path, Path]:
    manifest_path, sources_json, source_root, val_json = _write_synthetic_val_source(root, count)
    bench_root = root / "benchmarks"
    bench_root.mkdir(parents=True, exist_ok=True)
    results = {}
    for tier_name, tier_suffix in (
        ("val256_mild", "mild"),
        ("val256_medium", "medium"),
        ("val256_severe", "severe"),
    ):
        results[tier_name] = build_benchmark_from_json(
            name=tier_name,
            manifest=manifest_path,
            sources=sources_json,
            benchmark_json=val_json,
            tier=tier_suffix,
            base_seed=BENCHMARK_SEEDS[("val", tier_suffix)],
            output_dir=bench_root / tier_name,
            workers=1,
            source_roots=[f"celebamask_hq={source_root}"],
            allow_unpinned_env=True,
        )
    index_path = bench_root / "b1_benchmarks_index.json"
    index_path.write_text(json.dumps({"benchmarks": results}, indent=2) + "\n", encoding="utf-8")
    return bench_root, val_json, index_path


class PhaseB2ZeroShotValTests(unittest.TestCase):
    def test_select_deterministic_val_vis_ids_and_reject_test_json(self):
        repo_root = Path(__file__).resolve().parent.parent
        val_json = repo_root / "benchmarks/celebahq_val_256.json"
        test_json = repo_root / "benchmarks/celebahq_test_2824.json"
        self.assertTrue(val_json.is_file())

        first = select_deterministic_val_vis_ids(val_json, count=2)
        second = select_deterministic_val_vis_ids(val_json, count=2)
        self.assertEqual(first["ids"], second["ids"])
        self.assertEqual(len(first["ids"]), 2)
        self.assertEqual(len(set(first["ids"])), 2)
        val_ids = set(json.loads(val_json.read_text(encoding="utf-8"))["ids"])
        self.assertTrue(set(first["ids"]).issubset(val_ids))

        # Verify against independent manual SHA-256 sort
        expected_top2 = [
            item[1]
            for item in sorted(
                (hashlib.sha256(f"track_b_b2_vis:2026:{cid}".encode("utf-8")).hexdigest(), cid)
                for cid in val_ids
            )[:2]
        ]
        self.assertEqual(first["ids"], expected_top2)

        with self.assertRaises(ValueError):
            select_deterministic_val_vis_ids(test_json, count=2)

    def test_rejects_test_paths_and_wrong_count_and_nonfinite_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench_root, val_json, index_path = _build_three_frozen_val_tiers(root, count=4)
            vis_json = root / "selected_val_ids.json"
            select_deterministic_val_vis_ids(val_json, count=2, output_json=vis_json)
            vis_ids = set(json.loads(vis_json.read_text(encoding="utf-8"))["ids"])

            # Refuse test_* path
            test_bench = root / "benchmarks/test_mild"
            test_bench.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(ValueError):
                verify_val_only_benchmarks(root / "test_dir")

            class _NaNModel(nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    out = torch.nn.functional.interpolate(
                        x, scale_factor=4, mode="bicubic", align_corners=False
                    )
                    out[0, 0, 0, 0] = float("nan")
                    return out

            class _ZeroLPIPS(nn.Module):
                def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                    return torch.zeros((a.shape[0], 1, 1, 1), dtype=torch.float32)

            lpips_dummy = LPIPSMetric(
                _ZeroLPIPS().eval(),
                torch.device("cpu"),
                {"library": "dummy", "net": "alex", "version": "0.1", "crop_border": 0},
            )

            # Wrong expected count (default 256 vs 4) must raise ValueError
            with self.assertRaises(ValueError):
                evaluate_single_val_tier(
                    tier_name="val256_mild",
                    bench_dir=bench_root / "val256_mild",
                    method="sparnet",
                    model=_NaNModel().eval(),
                    lpips_metric=lpips_dummy,
                    device=torch.device("cpu"),
                    output_csv=root / "wrong_count.csv",
                    vis_samples_dir=None,
                    vis_ids=vis_ids,
                    expected_count=DEFAULT_EXPECTED_COUNT,
                    workers=0,
                )

            # NaN output must raise FloatingPointError
            with self.assertRaises(FloatingPointError):
                evaluate_single_val_tier(
                    tier_name="val256_mild",
                    bench_dir=bench_root / "val256_mild",
                    method="sparnet",
                    model=_NaNModel().eval(),
                    lpips_metric=lpips_dummy,
                    device=torch.device("cpu"),
                    output_csv=root / "nan_out.csv",
                    vis_samples_dir=None,
                    vis_ids=vis_ids,
                    expected_count=4,
                    workers=0,
                )

            # NaN LPIPS metric must raise FloatingPointError
            class _NaNLPIPS(nn.Module):
                def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                    return torch.tensor([[[[float("nan")]]]], dtype=torch.float32)

            with self.assertRaises(FloatingPointError):
                evaluate_single_val_tier(
                    tier_name="val256_mild",
                    bench_dir=bench_root / "val256_mild",
                    method="bicubic",
                    model=None,
                    lpips_metric=LPIPSMetric(_NaNLPIPS().eval(), torch.device("cpu"), {}),
                    device=torch.device("cpu"),
                    output_csv=root / "nan_metric.csv",
                    vis_samples_dir=None,
                    vis_ids=vis_ids,
                    expected_count=4,
                    workers=0,
                )

            # Corrupt PNG hash in val tier must fail verify_val_only_benchmarks
            hr_png = next((bench_root / "val256_mild/val/hr").glob("*.png"))
            hr_png.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                verify_val_only_benchmarks(
                    bench_root,
                    index_json=index_path,
                    val_benchmark_json=val_json,
                    expected_count=4,
                    workers=1,
                )

    def test_step0_candidate_registry_keeps_step0_when_finetune_is_worse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            method_jsons: dict[str, Path] = {}
            base_scores = {
                "bicubic": 0.42,
                "sparnet": 0.25,
                "hifacegan": 0.27,
                "psfrgan": 0.24,
            }
            for m, macro_lpips in base_scores.items():
                jpath = root / f"{m}_step0.json"
                per_tier = {
                    t: {
                        "psnr_rgb_mean": 28.0 - 0.5 * idx,
                        "ssim_rgb_mean": 0.85 - 0.02 * idx,
                        "lpips_mean": macro_lpips,
                        "count": 256,
                    }
                    for idx, t in enumerate(VAL_TIERS)
                }
                macro = summarize_three_tiers(per_tier)
                payload = {
                    "method": m,
                    "step": 0,
                    "model_provenance": {
                        "checkpoint_path": None if m == "bicubic" else f"/ckpts/{m}.pt",
                        "checkpoint_sha256": None if m == "bicubic" else f"sha_{m}_0",
                        "init_step": 0 if m == "bicubic" else 10000,
                        "upstream_commit": None if m == "bicubic" else f"commit_{m}",
                    },
                    "per_tier": per_tier,
                    "macro_mean": macro,
                }
                jpath.write_text(json.dumps(payload), encoding="utf-8")
                method_jsons[m] = jpath

            reg_path = root / "candidate_registry.json"
            reg = build_candidate_registry(method_jsons, reg_path)
            self.assertEqual(reg["models"]["sparnet"]["best_candidate"]["step"], 0)
            self.assertAlmostEqual(reg["models"]["sparnet"]["best_candidate"]["macro_mean_lpips"], 0.25)

            # Fine-tune step 1000 yields worse LPIPS (0.31 > 0.25) -> Step 0 MUST remain best_candidate!
            worse_json = root / "sparnet_step1000.json"
            worse_tiers = {
                t: {"psnr_rgb_mean": 27.0, "ssim_rgb_mean": 0.80, "lpips_mean": 0.31, "count": 256}
                for t in VAL_TIERS
            }
            worse_json.write_text(
                json.dumps({"method": "sparnet", "step": 1000, "per_tier": worse_tiers, "macro_mean": summarize_three_tiers(worse_tiers)}),
                encoding="utf-8",
            )
            reg_after_worse = register_candidate_checkpoint(
                registry_path=reg_path,
                arch="sparnet",
                step=1000,
                tag="step001000",
                checkpoint_path="/ckpts/sparnet_1000.pt",
                checkpoint_sha256="sha_1000",
                val_json_path=worse_json,
            )
            self.assertEqual(len(reg_after_worse["models"]["sparnet"]["candidates"]), 2)
            self.assertEqual(reg_after_worse["models"]["sparnet"]["best_candidate"]["step"], 0)
            self.assertTrue(reg_after_worse["models"]["sparnet"]["best_candidate"]["is_step0_baseline"])

            # Fine-tune step 2000 strictly better LPIPS (0.19 < 0.25) -> becomes best_candidate
            better_json = root / "sparnet_step2000.json"
            better_tiers = {
                t: {"psnr_rgb_mean": 29.0, "ssim_rgb_mean": 0.88, "lpips_mean": 0.19, "count": 256}
                for t in VAL_TIERS
            }
            better_json.write_text(
                json.dumps({"method": "sparnet", "step": 2000, "per_tier": better_tiers, "macro_mean": summarize_three_tiers(better_tiers)}),
                encoding="utf-8",
            )
            reg_after_better = register_candidate_checkpoint(
                registry_path=reg_path,
                arch="sparnet",
                step=2000,
                tag="step002000",
                checkpoint_path="/ckpts/sparnet_2000.pt",
                checkpoint_sha256="sha_2000",
                val_json_path=better_json,
            )
            self.assertEqual(reg_after_better["models"]["sparnet"]["best_candidate"]["step"], 2000)
            self.assertAlmostEqual(reg_after_better["models"]["sparnet"]["best_candidate"]["macro_mean_lpips"], 0.19)

    def test_end_to_end_synthetic_b2_pipeline_and_grids(self):
        class _DummySR(nn.Module):
            def __init__(self, scale: float, with_parse: bool = False):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(scale))
                if with_parse:
                    self.parse_net = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1))
                    for p in self.parse_net.parameters():
                        p.requires_grad = False
                    self.parse_net.eval()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                up = torch.nn.functional.interpolate(
                    x, scale_factor=4, mode="bicubic", align_corners=False
                )
                return (up * self.weight).clamp(-1.0, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench_root, val_json, index_path = _build_three_frozen_val_tiers(root, count=4)
            out_dir = root / "track_b_b2_v1"
            vis_json = out_dir / "visuals/selected_val_ids.json"
            select_deterministic_val_vis_ids(val_json, count=2, output_json=vis_json)

            fake_ckpt = root / "dummy_ckpt.pt"
            fake_fpn = root / "dummy_fpn.pt"
            fake_ckpt.write_bytes(b"ckpt")
            fake_fpn.write_bytes(b"fpn")

            def _mock_loader(arch, ckpt_path, fpn_path, upstream, device):
                scales = {"sparnet": 0.99, "hifacegan": 0.97, "psfrgan": 0.98}
                m = _DummySR(scales[arch], with_parse=(arch == "psfrgan")).to(device)
                meta = {
                    "architecture": arch,
                    "checkpoint_path": str(ckpt_path),
                    "checkpoint_sha256": sha256_file(ckpt_path),
                    "init_step": 25000 if arch == "sparnet" else 10000,
                    "upstream_commit": f"commit_{arch}",
                }
                if arch == "psfrgan":
                    meta["fpn_checkpoint"] = str(fpn_path)
                    meta["fpn_sha256"] = sha256_file(fpn_path)
                    meta["fpn_step"] = 10000
                return m, meta

            with mock.patch("tools.b2_zero_shot_val.load_track_a_model", side_effect=_mock_loader):
                for method in ("bicubic", "sparnet", "hifacegan", "psfrgan"):
                    res = evaluate_method_zero_shot(
                        method=method,
                        benchmarks_root=bench_root,
                        checkpoint=None if method == "bicubic" else fake_ckpt,
                        fpn_checkpoint=fake_fpn if method == "psfrgan" else None,
                        upstream=None,
                        output_dir=out_dir,
                        vis_ids_json=vis_json,
                        benchmarks_index=index_path,
                        val_benchmark_json=val_json,
                        expected_count=4,
                        workers=0,
                        allow_cpu=True,
                        untrained_lpips_for_test=True,
                    )
                    self.assertEqual(res["macro_mean"]["total_images"], 12)
                    self.assertEqual(res["guardrails"]["optimizer_steps"], 0)
                    self.assertEqual(res["guardrails"]["test_inference"], 0)

            report = compile_b2_report(
                output_dir=out_dir,
                benchmarks_root=bench_root,
                vis_ids_json=vis_json,
            )
            self.assertEqual(report["expected_count_per_tier"], 4)
            self.assertEqual(report["guardrails"]["optimizer_steps"], 0)
            self.assertFalse(report["guardrails"]["long_training_started"])
            self.assertEqual(report["guardrails"]["test_visuals"], 0)
            self.assertTrue(report["psfrgan_fpn_verification"]["state_unchanged"])

            vis_manifest = json.loads((out_dir / "visuals/visuals_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(set(vis_manifest["grids"].keys()), set(VAL_TIERS))
            for tier_name in VAL_TIERS:
                grid_info = vis_manifest["grids"][tier_name]
                self.assertEqual(
                    grid_info["columns"],
                    ["lr_bicubic", "sparnet", "hifacegan", "psfrgan", "hr"],
                )
                grid_path = Path(grid_info["grid_png"])
                self.assertTrue(grid_path.is_file())
                with Image.open(grid_path) as img:
                    self.assertEqual(img.mode, "RGB")
                    self.assertEqual(img.width, 5 * 512 + 4 * 8 + 2 * 16)

    def test_estimate_b3_cost_uses_exact_25_periodic_evals(self):
        fake_probe = {
            "probes": {
                "sparnet_t4": {"device": "Tesla T4", "sec_per_step_mean_steady": 0.34},
                "hifacegan_t4": {"device": "Tesla T4", "sec_per_step_mean_steady": 0.49},
            }
        }
        t4_est = estimate_b3_cost(
            method="sparnet",
            device_name="Tesla T4",
            val_eval_wall_seconds=120.0,
            val_eval_infer_seconds=70.0,
            val_eval_metric_seconds=45.0,
            b1_probe_report=fake_probe,
        )
        self.assertEqual(t4_est["gpu_tier"], "T4")
        self.assertEqual(t4_est["periodic_val_over_25000_steps"]["num_periodic_evals"], 25)
        self.assertAlmostEqual(
            t4_est["periodic_val_over_25000_steps"]["periodic_25_evals_wall_seconds"], 3000.0
        )
        self.assertTrue(t4_est["training_25000_steps_reference"]["same_gpu_as_b2_validation"])
        self.assertIsNotNone(t4_est["training_25000_steps_reference"]["estimated_total_b3_gpu_usd"])

        l4_est = estimate_b3_cost(
            method="hifacegan",
            device_name="NVIDIA L4",
            val_eval_wall_seconds=90.0,
            val_eval_infer_seconds=50.0,
            val_eval_metric_seconds=35.0,
            b1_probe_report=fake_probe,
        )
        self.assertEqual(l4_est["gpu_tier"], "L4")
        self.assertFalse(l4_est["training_25000_steps_reference"]["same_gpu_as_b2_validation"])
        self.assertIsNone(l4_est["training_25000_steps_reference"]["estimated_total_b3_gpu_usd"])
        self.assertAlmostEqual(
            l4_est["periodic_val_over_25000_steps"]["periodic_25_evals_wall_seconds"], 2250.0
        )


if __name__ == "__main__":
    unittest.main()
