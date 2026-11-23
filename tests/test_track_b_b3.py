"""Unit tests for Phase B3: Candidate selection, deterministic resume, and stability guardrails."""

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

from face_sr.candidate_selection import (
    SELECTION_METRIC,
    SELECTION_TOLERANCE,
    create_model_candidate_registry,
    evaluate_candidate_selection,
    merge_candidate_registries,
    update_model_candidate_registry,
)
from face_sr.metrics import LPIPSMetric
from tools.b1_calibration_and_profile import sha256_file
from tools.b3_train import atomic_save_checkpoint, train_track_b_model
from tools.build_track_b_pairs import BENCHMARK_SEEDS, build_benchmark_from_json


def _write_synthetic_train_and_val_sources(
    root: Path, train_count: int = 4, val_count: int = 4
) -> tuple[Path, Path, Path, Path, Path]:
    source_root = root / "source_imgs"
    source_root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.csv"
    sources_json = root / "sources.json"
    val_json = root / "val_subset.json"

    val_ids: list[str] = []
    manifest_rows: list[dict[str, str]] = []

    # Train images
    for idx in range(train_count):
        image_id = str(1000 + idx)
        img_path = source_root / f"{image_id}.png"
        rng = np.random.default_rng(200 + idx)
        arr = rng.integers(30, 220, size=(512, 512, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_path, format="PNG")
        manifest_rows.append(
            {
                "source": "celebamask_hq",
                "image_id": image_id,
                "split": "train",
                "relative_hr_path": f"{image_id}.png",
                "width": "512",
                "height": "512",
                "sha256": sha256_file(img_path),
            }
        )

    # Val images
    for idx in range(val_count):
        image_id = str(9000 + idx)
        canonical_id = f"celebamask_hq:{image_id}"
        val_ids.append(canonical_id)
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
                "count": val_count,
                "ids": val_ids,
            }
        ),
        encoding="utf-8",
    )

    bench_root = root / "benchmarks"
    bench_root.mkdir(parents=True, exist_ok=True)
    bench_results = {}
    for tier_name, tier_suffix in (
        ("val256_mild", "mild"),
        ("val256_medium", "medium"),
        ("val256_severe", "severe"),
    ):
        bench_results[tier_name] = build_benchmark_from_json(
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
    index_path.write_text(json.dumps({"benchmarks": bench_results}, indent=2) + "\n", encoding="utf-8")
    return manifest_path, sources_json, source_root, bench_root, val_json


class CandidateSelectionProtocolTests(unittest.TestCase):
    def test_improvement_beyond_tolerance_wins(self):
        best = {"adaptation_step": 0, SELECTION_METRIC: 0.42000}
        # Improvement > 1e-4 (0.42000 - 0.41980 = 0.00020 > 0.0001)
        new_cand = {"adaptation_step": 1000, SELECTION_METRIC: 0.41980}
        won, reason = evaluate_candidate_selection(
            best_candidate=best, new_candidate=new_cand, tolerance=SELECTION_TOLERANCE
        )
        self.assertTrue(won)
        self.assertEqual(reason, "strict_improvement")

    def test_regression_beyond_tolerance_loses(self):
        best = {"adaptation_step": 0, SELECTION_METRIC: 0.42000}
        new_cand = {"adaptation_step": 1000, SELECTION_METRIC: 0.42150}
        won, reason = evaluate_candidate_selection(
            best_candidate=best, new_candidate=new_cand, tolerance=SELECTION_TOLERANCE
        )
        self.assertFalse(won)
        self.assertEqual(reason, "regression")

    def test_tie_within_tolerance_retains_step0_over_later_steps(self):
        best = {"adaptation_step": 0, SELECTION_METRIC: 0.42000}
        # Score is slightly lower by 5e-5 (within +/- 1e-4 tolerance)
        new_cand = {"adaptation_step": 1000, SELECTION_METRIC: 0.41995}
        won, reason = evaluate_candidate_selection(
            best_candidate=best, new_candidate=new_cand, tolerance=SELECTION_TOLERANCE
        )
        # Because 1000 >= 0, Step 0 wins the tie!
        self.assertFalse(won)
        self.assertEqual(reason, "tie_retains_earlier_step")

        # Score is slightly higher by 5e-5 (within +/- 1e-4 tolerance)
        new_cand2 = {"adaptation_step": 2000, SELECTION_METRIC: 0.42005}
        won2, reason2 = evaluate_candidate_selection(
            best_candidate=best, new_candidate=new_cand2, tolerance=SELECTION_TOLERANCE
        )
        self.assertFalse(won2)
        self.assertEqual(reason2, "tie_retains_earlier_step")

    def test_tie_broken_by_smaller_step_if_new_is_earlier(self):
        # Suppose best candidate had step 2000
        best = {"adaptation_step": 2000, SELECTION_METRIC: 0.41500}
        # Candidate with step 1000 within tie tolerance
        new_cand = {"adaptation_step": 1000, SELECTION_METRIC: 0.41505}
        won, reason = evaluate_candidate_selection(
            best_candidate=best, new_candidate=new_cand, tolerance=SELECTION_TOLERANCE
        )
        self.assertTrue(won)
        self.assertEqual(reason, "tie_broken_by_smaller_step")

    def test_non_finite_scores_raise_floating_point_error(self):
        valid = {"adaptation_step": 0, SELECTION_METRIC: 0.42000}
        nan_cand = {"adaptation_step": 1000, SELECTION_METRIC: float("nan")}
        inf_cand = {"adaptation_step": 1000, SELECTION_METRIC: float("inf")}

        with self.assertRaises(FloatingPointError):
            evaluate_candidate_selection(best_candidate=valid, new_candidate=nan_cand)

        with self.assertRaises(FloatingPointError):
            evaluate_candidate_selection(best_candidate=nan_cand, new_candidate=valid)

        with self.assertRaises(FloatingPointError):
            evaluate_candidate_selection(best_candidate=valid, new_candidate=inf_cand)

    def test_model_candidate_registry_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            registries: dict[str, Path] = {}
            for arch in ("sparnet", "hifacegan", "psfrgan"):
                reg_path = tmp_dir / f"candidate_registry_{arch}.json"
                step0 = {
                    "adaptation_step": 0,
                    SELECTION_METRIC: 0.40 if arch == "sparnet" else 0.50,
                    "macro_mean_psnr_rgb": 28.0,
                    "checkpoint_path": f"/runs/{arch}/best.pt",
                }
                create_model_candidate_registry(
                    architecture=arch, step0_candidate=step0, output_path=reg_path
                )
                registries[arch] = reg_path

            # Update sparnet with regression -> best stays step 0
            update_model_candidate_registry(
                registry_path=registries["sparnet"],
                new_candidate={
                    "adaptation_step": 1000,
                    SELECTION_METRIC: 0.45,
                    "macro_mean_psnr_rgb": 27.0,
                },
            )
            # Update sparnet with tie within 1e-4 -> step 0 still wins
            update_model_candidate_registry(
                registry_path=registries["sparnet"],
                new_candidate={
                    "adaptation_step": 2000,
                    SELECTION_METRIC: 0.39995,
                    "macro_mean_psnr_rgb": 28.1,
                },
            )
            # Update sparnet with improvement beyond 1e-4 -> step 3000 wins
            update_model_candidate_registry(
                registry_path=registries["sparnet"],
                new_candidate={
                    "adaptation_step": 3000,
                    SELECTION_METRIC: 0.38000,
                    "macro_mean_psnr_rgb": 28.5,
                },
            )

            # Merge all three
            merged_path = tmp_dir / "candidate_registry.json"
            merged = merge_candidate_registries(
                model_registries=registries,
                output_path=merged_path,
                bicubic_reference={SELECTION_METRIC: 0.4855},
            )
            self.assertTrue(merged_path.is_file())
            self.assertEqual(merged["models"]["sparnet"]["best_candidate"]["adaptation_step"], 3000)
            self.assertEqual(len(merged["models"]["sparnet"]["candidates"]), 4)  # step 0, 1000, 2000, 3000
            self.assertEqual(merged["models"]["hifacegan"]["best_candidate"]["adaptation_step"], 0)


class DeterministicResumeAndGuardrailsTests(unittest.TestCase):
    def test_deterministic_resume_across_epoch_and_offset(self):
        class _ToySR(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 3, 3, padding=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                up = torch.nn.functional.interpolate(
                    x, scale_factor=4, mode="bicubic", align_corners=False
                )
                return torch.tanh(up + self.conv(up))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, sources_json, source_root, bench_root, val_json = (
                _write_synthetic_train_and_val_sources(root, train_count=3, val_count=4)
            )

            # Create dummy Track A checkpoint
            dummy_model = _ToySR()
            dummy_ckpt_path = root / "track_a_ckpt.pt"
            atomic_save_checkpoint(
                dummy_ckpt_path,
                {
                    "step": 25000,
                    "identity": {
                        "model": "SPARNet-x4-L1",
                        "model_args": {"min_ch": 32, "max_ch": 128, "res_depth": 10},
                        "upstream_commit": "b1a09862b7b8048c5a2544c9efd52461796ec895",
                    },
                    "model_state": dummy_model.state_dict(),
                },
            )

            step0_val_json = root / "step000000_val.json"
            step0_val_json.write_text(
                json.dumps(
                    {
                        "macro_mean": {
                            SELECTION_METRIC: 0.4200,
                            "psnr_rgb_mean": 27.5,
                            "ssim_rgb_mean": 0.75,
                        },
                        "per_tier": {
                            t: {"psnr_rgb_mean": 27.5, "ssim_rgb_mean": 0.75, "lpips_mean": 0.42}
                            for t in ("val256_mild", "val256_medium", "val256_severe")
                        },
                    }
                ),
                encoding="utf-8",
            )

            def _dummy_loader(architecture, checkpoint_path, fpn_checkpoint, upstream, device):
                m = _ToySR().to(device)
                c = torch.load(checkpoint_path, map_location=device, weights_only=False)
                m.load_state_dict(c["model_state"])
                meta = {
                    "architecture": architecture,
                    "checkpoint_path": str(checkpoint_path),
                    "checkpoint_sha256": sha256_file(checkpoint_path),
                    "init_step": 25000,
                    "upstream_commit": "commit_sparnet",
                    "model_args": {"min_ch": 32, "max_ch": 128, "res_depth": 10},
                }
                return m, meta

            out_dir_uninterrupted = root / "uninterrupted"
            out_dir_resumed = root / "resumed"

            with mock.patch("tools.b3_train.load_track_a_model", side_effect=_dummy_loader), \
                 mock.patch("tools.b3_train.load_track_b_checkpoint", side_effect=lambda **kw: _dummy_loader(**kw)[0]):
                # Run uninterrupted: 6 steps (train_count=3, so crosses epoch 0 -> epoch 1)
                res_uninterrupted = train_track_b_model(
                    architecture="sparnet",
                    checkpoint=dummy_ckpt_path,
                    fpn_checkpoint=None,
                    upstream=None,
                    manifest=manifest_path,
                    sources=sources_json,
                    source_root=source_root,
                    benchmarks_root=bench_root,
                    step0_val_json=step0_val_json,
                    output_dir=out_dir_uninterrupted,
                    target_steps=6,
                    val_interval=2,
                    expected_val_count=4,
                    workers=0,
                    allow_cpu=True,
                    allow_unpinned_env=True,
                    untrained_lpips_for_test=True,
                    untrained_vgg_for_test=True,
                    resume=False,
                )

                # Run in 2 segments: 3 steps first, then resume for remaining 3 steps
                train_track_b_model(
                    architecture="sparnet",
                    checkpoint=dummy_ckpt_path,
                    fpn_checkpoint=None,
                    upstream=None,
                    manifest=manifest_path,
                    sources=sources_json,
                    source_root=source_root,
                    benchmarks_root=bench_root,
                    step0_val_json=step0_val_json,
                    output_dir=out_dir_resumed,
                    target_steps=3,
                    val_interval=2,
                    expected_val_count=4,
                    workers=0,
                    allow_cpu=True,
                    allow_unpinned_env=True,
                    untrained_lpips_for_test=True,
                    untrained_vgg_for_test=True,
                    resume=False,
                )

                res_resumed = train_track_b_model(
                    architecture="sparnet",
                    checkpoint=dummy_ckpt_path,
                    fpn_checkpoint=None,
                    upstream=None,
                    manifest=manifest_path,
                    sources=sources_json,
                    source_root=source_root,
                    benchmarks_root=bench_root,
                    step0_val_json=step0_val_json,
                    output_dir=out_dir_resumed,
                    target_steps=6,
                    val_interval=2,
                    expected_val_count=4,
                    workers=0,
                    allow_cpu=True,
                    allow_unpinned_env=True,
                    untrained_lpips_for_test=True,
                    untrained_vgg_for_test=True,
                    resume=True,
                )

            # Compare step logs
            lines_unint = [
                json.loads(line)
                for line in (out_dir_uninterrupted / "train_log.jsonl")
                .read_text(encoding="utf-8")
                .strip()
                .splitlines()
            ]
            lines_resumed = [
                json.loads(line)
                for line in (out_dir_resumed / "train_log.jsonl")
                .read_text(encoding="utf-8")
                .strip()
                .splitlines()
            ]
            self.assertEqual(len(lines_unint), 6)
            self.assertEqual(len(lines_resumed), 6)

            for step_idx in range(6):
                u = lines_unint[step_idx]
                r = lines_resumed[step_idx]
                self.assertEqual(u["sample_id"], r["sample_id"])
                self.assertEqual(u["tier"], r["tier"])
                self.assertEqual(u["epoch"], r["epoch"])
                self.assertEqual(u["offset"], r["offset"])
                self.assertAlmostEqual(u["loss_total"], r["loss_total"], places=5)

            # Compare final checkpoint sha
            ckpt_unint = torch.load(out_dir_uninterrupted / "latest.pt", weights_only=False)
            ckpt_resumed = torch.load(out_dir_resumed / "latest.pt", weights_only=False)
            self.assertEqual(ckpt_unint["adaptation_step"], 6)
            self.assertEqual(ckpt_resumed["adaptation_step"], 6)
            for k in ckpt_unint["model_state"]:
                self.assertTrue(
                    torch.allclose(
                        ckpt_unint["model_state"][k], ckpt_resumed["model_state"][k], atol=1e-6
                    )
                )

    def _setup_toy_environment(self, root: Path, train_count: int = 6, val_count: int = 4):
        class _ToySR(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 3, 3, padding=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                up = torch.nn.functional.interpolate(
                    x, scale_factor=4, mode="bicubic", align_corners=False
                )
                return torch.tanh(up + self.conv(up))

        manifest_path, sources_json, source_root, bench_root, val_json = (
            _write_synthetic_train_and_val_sources(root, train_count=train_count, val_count=val_count)
        )

        dummy_model = _ToySR()
        dummy_ckpt_path = root / "track_a_ckpt.pt"
        atomic_save_checkpoint(
            dummy_ckpt_path,
            {
                "step": 25000,
                "identity": {
                    "model": "SPARNet-x4-L1",
                    "model_args": {"min_ch": 32, "max_ch": 128, "res_depth": 10},
                    "upstream_commit": "b1a09862b7b8048c5a2544c9efd52461796ec895",
                },
                "model_state": dummy_model.state_dict(),
            },
        )

        step0_val_json = root / "step000000_val.json"
        step0_val_json.write_text(
            json.dumps(
                {
                    "macro_mean": {SELECTION_METRIC: 0.42, "psnr_rgb_mean": 27.5, "ssim_rgb_mean": 0.75},
                    "per_tier": {
                        t: {"psnr_rgb_mean": 27.5, "ssim_rgb_mean": 0.75, "lpips_mean": 0.42}
                        for t in ("val256_mild", "val256_medium", "val256_severe")
                    },
                }
            ),
            encoding="utf-8",
        )

        def _dummy_loader(architecture, checkpoint_path, fpn_checkpoint, upstream, device):
            m = _ToySR().to(device)
            c = torch.load(checkpoint_path, map_location=device, weights_only=False)
            m.load_state_dict(c["model_state"])
            return m, {
                "architecture": architecture,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "init_step": 25000,
                "upstream_commit": "commit_sparnet",
                "model_args": {"min_ch": 32, "max_ch": 128, "res_depth": 10},
            }

        return dummy_ckpt_path, step0_val_json, manifest_path, sources_json, source_root, bench_root, _dummy_loader

    def test_stability_guardrails_amp_overflow_skip_and_continue(self):
        """Test non-finite gradient triggers AMP skip: scale decreases, params unchanged, and training continues."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dummy_ckpt_path, step0_val_json, manifest_path, sources_json, source_root, bench_root, _dummy_loader = (
                self._setup_toy_environment(root, train_count=6)
            )

            # Inject NaN gradient at step 2 on first attempt
            nan_injected_count = 0
            def inject_nan_once(step_idx: int, m: nn.Module) -> None:
                nonlocal nan_injected_count
                if step_idx == 2 and nan_injected_count == 0:
                    first_param = next(p for p in m.parameters() if p.requires_grad)
                    assert first_param.grad is not None
                    first_param.grad.view(-1)[0] = float("nan")
                    nan_injected_count += 1

            out_dir = root / "skip_continue_test"
            with mock.patch("tools.b3_train.load_track_a_model", side_effect=_dummy_loader), \
                 mock.patch("tools.b3_train.load_track_b_checkpoint", side_effect=lambda **kw: _dummy_loader(**kw)[0]):
                summary = train_track_b_model(
                    architecture="sparnet",
                    checkpoint=dummy_ckpt_path,
                    fpn_checkpoint=None,
                    upstream=None,
                    manifest=manifest_path,
                    sources=sources_json,
                    source_root=source_root,
                    benchmarks_root=bench_root,
                    step0_val_json=step0_val_json,
                    output_dir=out_dir,
                    target_steps=4,
                    val_interval=2,
                    expected_val_count=4,
                    workers=0,
                    allow_cpu=True,
                    allow_unpinned_env=True,
                    untrained_lpips_for_test=True,
                    untrained_vgg_for_test=True,
                    resume=False,
                    step_hook=inject_nan_once,
                )

            self.assertEqual(summary["status"], "COMPLETED")
            self.assertEqual(summary["total_skips"], 1)
            self.assertEqual(summary["optimizer_steps_completed"], 4)
            self.assertEqual(summary["adaptation_steps_completed"], 4)

            # Verify train_log.jsonl logged the skip
            log_lines = [
                json.loads(line)
                for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
            ]
            skipped_entries = [line for line in log_lines if line.get("optimizer_step_skipped")]
            self.assertEqual(len(skipped_entries), 1)
            self.assertTrue(skipped_entries[0]["amp_scale_after"] < skipped_entries[0]["amp_scale_before"])
            self.assertEqual(skipped_entries[0]["consecutive_skips"], 1)

    def test_stability_guardrails_consecutive_skips_halt_at_three(self):
        """Test three consecutive AMP skips halt training before optimizer step."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dummy_ckpt_path, step0_val_json, manifest_path, sources_json, source_root, bench_root, _dummy_loader = (
                self._setup_toy_environment(root, train_count=6)
            )

            # Always inject NaN on step >= 2
            def inject_always_nan(step_idx: int, m: nn.Module) -> None:
                if step_idx >= 2:
                    first_param = next(p for p in m.parameters() if p.requires_grad)
                    assert first_param.grad is not None
                    first_param.grad.view(-1)[0] = float("nan")

            out_dir = root / "halt_consecutive_skips"
            with mock.patch("tools.b3_train.load_track_a_model", side_effect=_dummy_loader), \
                 mock.patch("tools.b3_train.load_track_b_checkpoint", side_effect=lambda **kw: _dummy_loader(**kw)[0]):
                summary = train_track_b_model(
                    architecture="sparnet",
                    checkpoint=dummy_ckpt_path,
                    fpn_checkpoint=None,
                    upstream=None,
                    manifest=manifest_path,
                    sources=sources_json,
                    source_root=source_root,
                    benchmarks_root=bench_root,
                    step0_val_json=step0_val_json,
                    output_dir=out_dir,
                    target_steps=5,
                    val_interval=2,
                    expected_val_count=4,
                    workers=0,
                    allow_cpu=True,
                    allow_unpinned_env=True,
                    untrained_lpips_for_test=True,
                    untrained_vgg_for_test=True,
                    resume=False,
                    step_hook=inject_always_nan,
                )

            self.assertEqual(summary["status"], "HALTED_CONSECUTIVE_AMP_SKIPS")
            self.assertEqual(summary["total_skips"], 3)
            self.assertEqual(summary["optimizer_steps_completed"], 1)

    def test_stability_guardrails_consecutive_skips_reset_on_finite_step(self):
        """Test that one skip followed by a finite step resets consecutive_skips to 0."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dummy_ckpt_path, step0_val_json, manifest_path, sources_json, source_root, bench_root, _dummy_loader = (
                self._setup_toy_environment(root, train_count=8)
            )

            # Inject NaN at step 2 (first attempt), then allow retry to succeed;
            # then inject NaN at step 4 (first attempt), then allow retry to succeed.
            skip_steps = {2: 0, 4: 0}
            def inject_selective_nan(step_idx: int, m: nn.Module) -> None:
                if step_idx in skip_steps and skip_steps[step_idx] == 0:
                    first_param = next(p for p in m.parameters() if p.requires_grad)
                    assert first_param.grad is not None
                    first_param.grad.view(-1)[0] = float("nan")
                    skip_steps[step_idx] += 1

            out_dir = root / "reset_consecutive_skips"
            with mock.patch("tools.b3_train.load_track_a_model", side_effect=_dummy_loader), \
                 mock.patch("tools.b3_train.load_track_b_checkpoint", side_effect=lambda **kw: _dummy_loader(**kw)[0]):
                summary = train_track_b_model(
                    architecture="sparnet",
                    checkpoint=dummy_ckpt_path,
                    fpn_checkpoint=None,
                    upstream=None,
                    manifest=manifest_path,
                    sources=sources_json,
                    source_root=source_root,
                    benchmarks_root=bench_root,
                    step0_val_json=step0_val_json,
                    output_dir=out_dir,
                    target_steps=5,
                    val_interval=2,
                    expected_val_count=4,
                    workers=0,
                    allow_cpu=True,
                    allow_unpinned_env=True,
                    untrained_lpips_for_test=True,
                    untrained_vgg_for_test=True,
                    resume=False,
                    step_hook=inject_selective_nan,
                )

            self.assertEqual(summary["status"], "COMPLETED")
            self.assertEqual(summary["total_skips"], 2)
            self.assertEqual(summary["optimizer_steps_completed"], 5)

            # Read log lines to verify each skip had consecutive_skips == 1
            log_lines = [
                json.loads(line)
                for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
            ]
            skips = [line for line in log_lines if line.get("optimizer_step_skipped")]
            self.assertEqual(len(skips), 2)
            self.assertEqual(skips[0]["consecutive_skips"], 1)
            self.assertEqual(skips[1]["consecutive_skips"], 1)

    def test_resume_after_amp_skip(self):
        """Test resume after AMP skip: checkpoint holds updated scaler scale and advanced offset."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dummy_ckpt_path, step0_val_json, manifest_path, sources_json, source_root, bench_root, _dummy_loader = (
                self._setup_toy_environment(root, train_count=8)
            )

            # Halt by raising KeyboardInterrupt immediately after step 2 skip
            class _HaltAfterSkip(Exception):
                pass

            step2_skip_seen = False
            def inject_and_halt(step_idx: int, m: nn.Module) -> None:
                nonlocal step2_skip_seen
                if step_idx == 2:
                    if not step2_skip_seen:
                        first_param = next(p for p in m.parameters() if p.requires_grad)
                        assert first_param.grad is not None
                        first_param.grad.view(-1)[0] = float("nan")
                        step2_skip_seen = True
                    else:
                        raise _HaltAfterSkip("Halt right after skip saved latest.pt")

            out_dir = root / "resume_after_skip_test"
            with mock.patch("tools.b3_train.load_track_a_model", side_effect=_dummy_loader), \
                 mock.patch("tools.b3_train.load_track_b_checkpoint", side_effect=lambda **kw: _dummy_loader(**kw)[0]):
                try:
                    train_track_b_model(
                        architecture="sparnet",
                        checkpoint=dummy_ckpt_path,
                        fpn_checkpoint=None,
                        upstream=None,
                        manifest=manifest_path,
                        sources=sources_json,
                        source_root=source_root,
                        benchmarks_root=bench_root,
                        step0_val_json=step0_val_json,
                        output_dir=out_dir,
                        target_steps=5,
                        val_interval=2,
                        expected_val_count=4,
                        workers=0,
                        allow_cpu=True,
                        allow_unpinned_env=True,
                        untrained_lpips_for_test=True,
                        untrained_vgg_for_test=True,
                        resume=False,
                        step_hook=inject_and_halt,
                    )
                except _HaltAfterSkip:
                    pass

            # Inspect latest.pt
            ckpt = torch.load(out_dir / "latest.pt", weights_only=False)
            self.assertEqual(ckpt["optimizer_steps_completed"], 1)
            self.assertEqual(ckpt["total_skips"], 1)
            self.assertTrue(ckpt["scaler_state"]["scale"] < 1024.0)

            # Resume cleanly to 4 steps without error
            with mock.patch("tools.b3_train.load_track_a_model", side_effect=_dummy_loader), \
                 mock.patch("tools.b3_train.load_track_b_checkpoint", side_effect=lambda **kw: _dummy_loader(**kw)[0]):
                summary_res = train_track_b_model(
                    architecture="sparnet",
                    checkpoint=dummy_ckpt_path,
                    fpn_checkpoint=None,
                    upstream=None,
                    manifest=manifest_path,
                    sources=sources_json,
                    source_root=source_root,
                    benchmarks_root=bench_root,
                    step0_val_json=step0_val_json,
                    output_dir=out_dir,
                    target_steps=4,
                    val_interval=2,
                    expected_val_count=4,
                    workers=0,
                    allow_cpu=True,
                    allow_unpinned_env=True,
                    untrained_lpips_for_test=True,
                    untrained_vgg_for_test=True,
                    resume=True,
                )

            self.assertEqual(summary_res["status"], "COMPLETED")
            self.assertEqual(summary_res["optimizer_steps_completed"], 4)
            self.assertEqual(summary_res["total_skips"], 1)
            self.assertTrue((out_dir / "resume_provenance.json").is_file())

    def test_cuda_amp_overflow_when_cuda_available(self):
        """Test real CUDA GradScaler handles overflow in CUDA-enabled environment."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available on this device")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dummy_ckpt_path, step0_val_json, manifest_path, sources_json, source_root, bench_root, _dummy_loader = (
                self._setup_toy_environment(root, train_count=6)
            )

            nan_injected_count = 0
            def inject_nan_step2(step_idx: int, m: nn.Module) -> None:
                nonlocal nan_injected_count
                if step_idx == 2 and nan_injected_count == 0:
                    p = next(param for param in m.parameters() if param.requires_grad)
                    assert p.grad is not None
                    p.grad.view(-1)[0] = float("nan")
                    nan_injected_count += 1

            out_dir = root / "cuda_overflow_test"
            with mock.patch("tools.b3_train.load_track_a_model", side_effect=_dummy_loader), \
                 mock.patch("tools.b3_train.load_track_b_checkpoint", side_effect=lambda **kw: _dummy_loader(**kw)[0]):
                summary = train_track_b_model(
                    architecture="sparnet",
                    checkpoint=dummy_ckpt_path,
                    fpn_checkpoint=None,
                    upstream=None,
                    manifest=manifest_path,
                    sources=sources_json,
                    source_root=source_root,
                    benchmarks_root=bench_root,
                    step0_val_json=step0_val_json,
                    output_dir=out_dir,
                    target_steps=4,
                    val_interval=2,
                    expected_val_count=4,
                    workers=0,
                    allow_cpu=False,
                    allow_unpinned_env=True,
                    untrained_lpips_for_test=True,
                    untrained_vgg_for_test=True,
                    resume=False,
                    step_hook=inject_nan_step2,
                )

            self.assertEqual(summary["status"], "COMPLETED")
            self.assertEqual(summary["total_skips"], 1)
            self.assertEqual(summary["optimizer_steps_completed"], 4)

    def test_load_track_b_checkpoint(self):
        """Verify load_track_b_checkpoint instantiates and loads model state correctly."""
        from tools.b3_train import load_track_b_checkpoint
        from face_sr.sparnet import make_sparnet

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_best.pt"
            net = make_sparnet(min_ch=32, max_ch=128, res_depth=10)
            payload = {
                "identity": {
                    "track": "B",
                    "architecture": "sparnet",
                    "model": "SPARNet-x4-L1",
                    "model_args": {"min_ch": 32, "max_ch": 128, "res_depth": 10},
                    "init_track_a_step": 25000,
                },
                "adaptation_step": 5000,
                "model_state": net.state_dict(),
            }
            torch.save(payload, ckpt_path)

            loaded = load_track_b_checkpoint(
                architecture="sparnet",
                checkpoint_path=ckpt_path,
                device=torch.device("cpu"),
            )
            loaded.eval()
            with torch.inference_mode():
                out = loaded(torch.zeros(1, 3, 128, 128))
            self.assertEqual(out.shape, (1, 3, 512, 512))
            self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
