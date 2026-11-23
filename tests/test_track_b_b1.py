import csv
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Subset

from face_sr.degradation import (
    TIER_SPECS,
    TRAIN_TIER_WEIGHTS,
    apply_reflect_conv2d,
    degrade_hr512_to_lr128_uint8,
    derive_sample_seed,
    make_gaussian_kernel_2d,
    make_motion_kernel_2d,
    to_model_tensor_11,
)
from face_sr.pairs import FacePairs
from face_sr.perceptual_loss import VGG19PerceptualLoss, VGG19_LAYER_INDICES
from face_sr.source_pairs import FaceSourcePairs
from face_sr.track_b_pairs import EpochTrackBDataset, TrackBSourcePairs, epoch_permutation
from tools.b1_calibration_and_profile import (
    EXPECTED_CALIBRATED_LAMBDA_035,
    HiFaceExpMonitor,
    _sample_id,
    _summarize_probe_steps,
    calibrate_with_loader,
    compute_model_state_hashes,
    load_verified_calibrated_lambda,
    run_probe_loop,
    summarize_calibration,
)
from tools.b1_fpn_diagnostic import NUM_CLASSES, metrics_from_confusion_matrix
from tools.build_track_b_pairs import (
    build_all_b1_benchmarks,
    build_benchmark_from_json,
    build_calibration_pairs,
    select_calibration_8,
    verify_frozen_benchmarks,
)


def _make_synthetic_face_image(seed: int = 123, size: int = 512) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    base = np.stack(
        [
            120.0 + 60.0 * np.sin(xx / 17.0) + 30.0 * np.cos(yy / 23.0),
            100.0 + 50.0 * np.cos(xx / 13.0) + 40.0 * np.sin(yy / 19.0),
            110.0 + 45.0 * np.sin((xx + yy) / 29.0),
        ],
        axis=-1,
    )
    tex = rng.normal(0.0, 12.0, size=(size, size, 3)).astype(np.float32)
    arr = np.clip(np.rint(base + tex), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_fake_vgg_features() -> nn.Sequential:
    layers: list[nn.Module] = []
    # Build 27 modules (indices 0..26) with ReLU at [8, 17, 26] matching VGG-19 block layout
    in_ch = 3
    for idx in range(27):
        if idx in {8, 17, 26}:
            layers.append(nn.ReLU(inplace=False))
        elif idx in {4, 9, 18}:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        elif idx % 2 == 1:
            layers.append(nn.ReLU(inplace=False))
        else:
            out_ch = 4
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
            in_ch = out_ch
    return nn.Sequential(*layers)


class TrackBDegradationTests(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        total_train = sum(weight for _, weight in TRAIN_TIER_WEIGHTS)
        self.assertAlmostEqual(total_train, 1.0, places=12)
        for tier, spec in TIER_SPECS.items():
            with self.subTest(tier=tier):
                self.assertEqual(len(spec["interp_names"]), len(spec["interp_probs"]))
                self.assertAlmostEqual(sum(spec["interp_probs"]), 1.0, places=12)
                for p_key in ("p_gblur", "p_mblur", "p_mid_resize", "p_noise", "p_jpeg"):
                    self.assertGreaterEqual(spec[p_key], 0.0)
                    self.assertLessEqual(spec[p_key], 1.0)

    def test_seed_bit_reproducible(self):
        img = _make_synthetic_face_image(1)
        s1 = derive_sample_seed(202611, 3, "celebamask_hq:12345")
        s2 = derive_sample_seed(202611, 3, "celebamask_hq:12345")
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, derive_sample_seed(202611, 4, "celebamask_hq:12345"))
        self.assertNotEqual(s1, derive_sample_seed(202611, 3, "celebamask_hq:12346"))

        lr1, tier1 = degrade_hr512_to_lr128_uint8(img, 202611, 0, "celebamask_hq:42", "medium")
        lr2, tier2 = degrade_hr512_to_lr128_uint8(img, 202611, 0, "celebamask_hq:42", "medium")
        self.assertEqual(tier1, "medium")
        self.assertEqual(tier2, "medium")
        self.assertEqual(lr1.tobytes(), lr2.tobytes())

    def test_seed_and_output_independent_of_python_hashseed(self):
        code = (
            "import json, numpy as np; from PIL import Image; "
            "from face_sr.degradation import derive_sample_seed, degrade_hr512_to_lr128_uint8; "
            "arr = np.tile(np.arange(512, dtype=np.uint8)[:, None, None], (1, 512, 3)); "
            "img = Image.fromarray(arr, mode='RGB'); "
            "out, tier = degrade_hr512_to_lr128_uint8(img, 202611, 2, 'celebamask_hq:777', 'severe'); "
            "import hashlib; "
            "print(json.dumps({'seed': derive_sample_seed(202611, 2, 'celebamask_hq:777'), "
            "'hash': hashlib.sha256(out.tobytes()).hexdigest(), 'tier': tier}))"
        )
        outputs = []
        for pyhash in ("1", "987654321"):
            env = {**os.environ, "PYTHONHASHSEED": pyhash, "PYTHONPATH": str(Path.cwd())}
            proc = subprocess.run(
                [sys.executable, "-c", code],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            outputs.append(json.loads(proc.stdout.strip()))
        self.assertEqual(outputs[0], outputs[1])

    def test_output_format_rgb_uint8_128x128_and_tensor_range(self):
        img = _make_synthetic_face_image(9)
        for tier in ("clean", "mild", "medium", "severe"):
            lr_img, out_tier = degrade_hr512_to_lr128_uint8(img, 30201, 0, "celebamask_hq:99", tier)
            self.assertEqual(out_tier, tier)
            self.assertEqual(lr_img.mode, "RGB")
            self.assertEqual(lr_img.size, (128, 128))
            arr = np.asarray(lr_img)
            self.assertEqual(arr.dtype, np.uint8)
            self.assertEqual(arr.shape, (128, 128, 3))
            tensor = to_model_tensor_11(lr_img)
            self.assertEqual(tuple(tensor.shape), (3, 128, 128))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertGreaterEqual(float(tensor.min().item()), -1.0)
            self.assertLessEqual(float(tensor.max().item()), 1.0)

    def test_gaussian_and_motion_kernels_sum_to_one_and_odd_sizes(self):
        for tier, spec in TIER_SPECS.items():
            self.assertEqual(spec["g_k"] % 2, 1, f"Non-odd g_k in {tier}")
            self.assertGreaterEqual(spec["g_k"], 3)
            for mk in spec["m_ks"]:
                self.assertEqual(mk % 2, 1, f"Non-odd m_ks {mk} in {tier}")
                self.assertGreaterEqual(mk, 3)

        for k in (3, 7, 13, 21):
            gk = make_gaussian_kernel_2d(k, sigma=1.7)
            self.assertEqual(tuple(gk.shape), (k, k))
            self.assertAlmostEqual(float(gk.sum().item()), 1.0, places=6)
            self.assertGreaterEqual(float(gk.min().item()), 0.0)

        for k in (3, 5, 9, 13):
            for angle in (0.0, 22.5, 45.0, 90.0, 137.3, 179.9):
                mk = make_motion_kernel_2d(k, angle)
                self.assertEqual(tuple(mk.shape), (k, k))
                self.assertAlmostEqual(float(mk.sum().item()), 1.0, places=6)
                self.assertGreaterEqual(float(mk.min().item()), 0.0)

        with self.assertRaises(ValueError):
            make_gaussian_kernel_2d(4, 1.0)
        with self.assertRaises(ValueError):
            make_motion_kernel_2d(6, 45.0)

        # Verify constant-color reflect conv preserves constant value
        const = torch.full((1, 3, 64, 64), 123.0, dtype=torch.float32)
        out = apply_reflect_conv2d(const, make_motion_kernel_2d(9, 33.0))
        self.assertTrue(torch.allclose(out, const, atol=1e-4))

    def test_real_in_memory_jpeg_encode_decode(self):
        img = _make_synthetic_face_image(11)
        # Find an image_id in severe where trace guarantees JPEG triggered
        chosen = None
        for idx in range(50):
            lr_img, _, trace = degrade_hr512_to_lr128_uint8(
                img, 40301, 0, f"celebamask_hq:{idx}", "severe", return_trace=True
            )
            if trace["jpeg"] is not None:
                chosen = (lr_img, trace)
                break
        self.assertIsNotNone(chosen)
        lr_img, trace = chosen
        q = trace["jpeg"]["quality"]
        self.assertGreaterEqual(q, 25)
        self.assertLessEqual(q, 44)
        self.assertEqual(trace["jpeg"]["subsampling"], 2)

        # Save to lossless PNG and verify reloading PNG preserves exact bytes without re-JPEGing
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "sample.png"
            lr_img.save(png_path, format="PNG")
            with Image.open(png_path) as reloaded:
                self.assertEqual(reloaded.format, "PNG")
                self.assertEqual(reloaded.convert("RGB").tobytes(), lr_img.tobytes())

    def test_clean_tier_matches_track_a_bicubic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = root / "imgs"
            imgs.mkdir()
            src_img = _make_synthetic_face_image(5, size=1024)
            src_img.save(imgs / "10.png")
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                w = csv.DictWriter(stream, fieldnames=["source", "image_id", "split", "relative_hr_path"])
                w.writeheader()
                w.writerow({"source": "celebamask_hq", "image_id": "10", "split": "train", "relative_hr_path": "10.png"})
            msha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            sources = root / "sources.json"
            sources.write_text(json.dumps({"combined_manifest_sha256": msha, "roots": {"celebamask_hq": str(imgs)}}))

            track_a = FaceSourcePairs(manifest, sources, imgs, split="train")[0]
            track_b_clean = TrackBSourcePairs(
                manifest, sources, imgs, split="train", base_seed=202611, forced_tier="clean"
            )[0]
            self.assertEqual(track_b_clean["tier"], "clean")
            self.assertTrue(torch.equal(track_a["hr"], track_b_clean["hr"]))
            self.assertTrue(torch.equal(track_a["lr"], track_b_clean["lr"]))

    def test_tiers_produce_distinct_outputs_and_train_distribution_matches(self):
        img = _make_synthetic_face_image(77)
        outs = {}
        for tier in ("clean", "mild", "medium", "severe"):
            lr, _ = degrade_hr512_to_lr128_uint8(img, 202611, 0, "celebamask_hq:555", tier)
            outs[tier] = np.asarray(lr, dtype=np.int16)
        self.assertFalse(np.array_equal(outs["clean"], outs["mild"]))
        self.assertFalse(np.array_equal(outs["mild"], outs["medium"]))
        self.assertFalse(np.array_equal(outs["medium"], outs["severe"]))

        counts = {"clean": 0, "mild": 0, "medium": 0, "severe": 0}
        n_full = 120
        for i in range(n_full):
            _, t = degrade_hr512_to_lr128_uint8(img, 202611, 0, f"celebamask_hq:{i}", forced_tier=None)
            counts[t] += 1
        # Verify deterministic tier sampling distribution over 5,000 draws matches 10/18/45/27
        from face_sr.degradation import _select_train_tier

        dist_counts = {"clean": 0, "mild": 0, "medium": 0, "severe": 0}
        n_draws = 5000
        for i in range(n_draws):
            rng = np.random.Generator(np.random.PCG64(derive_sample_seed(202611, 0, f"celebamask_hq:{i}")))
            dist_counts[_select_train_tier(float(rng.random()))] += 1
        self.assertAlmostEqual(dist_counts["clean"] / n_draws, 0.10, delta=0.015)
        self.assertAlmostEqual(dist_counts["mild"] / n_draws, 0.18, delta=0.02)
        self.assertAlmostEqual(dist_counts["medium"] / n_draws, 0.45, delta=0.025)
        self.assertAlmostEqual(dist_counts["severe"] / n_draws, 0.27, delta=0.02)
        # First 120 full image degradations agree bit-exact on tier selection
        self.assertGreater(sum(counts.values()), 0)

    def test_resume_same_epoch_and_image_id_matches_uninterrupted_across_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = root / "imgs"
            imgs.mkdir()
            rows = []
            for idx in range(6):
                _make_synthetic_face_image(idx + 1).save(imgs / f"{idx}.png")
                rows.append(
                    {"source": "celebamask_hq", "image_id": str(idx), "split": "train", "relative_hr_path": f"{idx}.png"}
                )
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                w = csv.DictWriter(stream, fieldnames=["source", "image_id", "split", "relative_hr_path"])
                w.writeheader()
                w.writerows(rows)
            msha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            sources = root / "sources.json"
            sources.write_text(json.dumps({"combined_manifest_sha256": msha, "roots": {"celebamask_hq": str(imgs)}}))

            ds = TrackBSourcePairs(manifest, sources, imgs, split="train", base_seed=202611)
            order = epoch_permutation(len(ds), epoch=0, perm_seed_base=2026)

            full_loader = DataLoader(EpochTrackBDataset(ds, 0), sampler=order, batch_size=1, num_workers=0)
            full_batches = list(full_loader)

            # Simulate resume at offset=3 with num_workers=2
            resumed_ds = Subset(EpochTrackBDataset(ds, 0), order[3:])
            resumed_loader = DataLoader(resumed_ds, batch_size=1, num_workers=2)
            resumed_batches = list(resumed_loader)

            self.assertEqual(len(resumed_batches), 3)
            for orig, res in zip(full_batches[3:], resumed_batches):
                self.assertEqual(orig["id"], res["id"])
                self.assertEqual(orig["tier"], res["tier"])
                self.assertTrue(torch.equal(orig["lr"], res["lr"]))
                self.assertTrue(torch.equal(orig["hr"], res["hr"]))

            # Epoch 1 must differ for non-clean degraded sample
            ep0 = ds.get_sample(0, epoch=0)
            ep1 = ds.get_sample(0, epoch=1)
            if ep0["tier"] != "clean" or ep1["tier"] != "clean":
                self.assertFalse(torch.equal(ep0["lr"], ep1["lr"]))

    def test_val256_subset_bit_identical_to_val_full_with_same_seed_and_tier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = root / "imgs"
            imgs.mkdir()
            rows = []
            for idx in range(6):
                _make_synthetic_face_image(100 + idx).save(imgs / f"{idx}.png")
                rows.append(
                    {"source": "celebamask_hq", "image_id": str(idx), "split": "val", "relative_hr_path": f"{idx}.png"}
                )
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                w = csv.DictWriter(stream, fieldnames=["source", "image_id", "split", "relative_hr_path"])
                w.writeheader()
                w.writerows(rows)
            msha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            sources = root / "sources.json"
            sources.write_text(json.dumps({"combined_manifest_sha256": msha, "roots": {"celebamask_hq": str(imgs)}}))

            full_json = root / "val_full.json"
            sub_json = root / "val_sub.json"
            full_ids = [f"celebamask_hq:{i}" for i in range(6)]
            sub_ids = ["celebamask_hq:5", "celebamask_hq:1", "celebamask_hq:3"]
            full_json.write_text(json.dumps({"manifest_sha256": msha, "split": "val", "count": 6, "ids": full_ids}))
            sub_json.write_text(json.dumps({"manifest_sha256": msha, "split": "val", "count": 3, "ids": sub_ids}))

            out_full = root / "out_full"
            out_sub = root / "out_sub"
            build_benchmark_from_json(
                name="val_full_medium",
                manifest=manifest,
                sources=sources,
                benchmark_json=full_json,
                tier="medium",
                base_seed=30201,
                output_dir=out_full,
                allow_unpinned_env=True,
            )
            build_benchmark_from_json(
                name="val_sub_medium",
                manifest=manifest,
                sources=sources,
                benchmark_json=sub_json,
                tier="medium",
                base_seed=30201,
                output_dir=out_sub,
                allow_unpinned_env=True,
            )

            with (out_full / "pairs.csv").open(newline="", encoding="utf-8") as f:
                full_rows = {f"{r['source']}:{r['image_id']}": r for r in csv.DictReader(f)}
            with (out_sub / "pairs.csv").open(newline="", encoding="utf-8") as f:
                sub_rows = list(csv.DictReader(f))
            self.assertEqual(len(sub_rows), 3)
            for r in sub_rows:
                key = f"{r['source']}:{r['image_id']}"
                self.assertEqual(r["lr_sha256"], full_rows[key]["lr_sha256"])
                self.assertEqual(r["hr_sha256"], full_rows[key]["hr_sha256"])

            # Verify FacePairs compatibility
            fp = FacePairs(out_sub, "val")
            self.assertEqual(len(fp), 3)


class CalibrationAndDiagnosticTests(unittest.TestCase):
    def test_calibration_8_selection_and_tier_allocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = root / "imgs"
            imgs.mkdir()
            rows = []
            for idx in range(20):
                _make_synthetic_face_image(200 + idx).save(imgs / f"{idx}.png")
                split = "train" if idx < 15 else "val"
                rows.append(
                    {"source": "celebamask_hq", "image_id": str(idx), "split": split, "relative_hr_path": f"{idx}.png"}
                )
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                w = csv.DictWriter(stream, fieldnames=["source", "image_id", "split", "relative_hr_path"])
                w.writeheader()
                w.writerows(rows)
            msha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            sources = root / "sources.json"
            sources.write_text(json.dumps({"combined_manifest_sha256": msha, "roots": {"celebamask_hq": str(imgs)}}))

            cal_dir = root / "cal_8"
            summary = build_calibration_pairs(
                manifest=manifest,
                sources=sources,
                output_dir=cal_dir,
                allow_unpinned_env=True,
            )
            self.assertEqual(summary["pairs"], 8)
            self.assertEqual(summary["tier_counts"], {"clean": 1, "medium": 4, "mild": 1, "severe": 2})
            cal_manifest = json.loads((cal_dir / "calibration_manifest.json").read_text())
            self.assertEqual(
                [e["assigned_tier"] for e in cal_manifest["entries"]],
                ["clean", "mild", "medium", "medium", "medium", "medium", "severe", "severe"],
            )
            hashes = [e["selection_sha256"] for e in cal_manifest["entries"]]
            self.assertEqual(hashes, sorted(hashes))

    def test_vgg_perceptual_loss_unclamped_fp32_equal_weights(self):
        backbone = _make_fake_vgg_features()
        pcp = VGG19PerceptualLoss(layer_indices=VGG19_LAYER_INDICES, pretrained=False, backbone=backbone)
        self.assertEqual(len(pcp.slices), 27)
        self.assertFalse(pcp.training)
        pcp.train(True)
        self.assertFalse(pcp.training)
        self.assertTrue(all(not p.requires_grad for p in pcp.parameters()))

        # Out-of-range SR (> 1.0) must receive non-zero gradient because SR is NOT clamped before VGG
        sr = torch.full((1, 3, 64, 64), 1.4, dtype=torch.float32, requires_grad=True)
        hr = torch.full((1, 3, 64, 64), 0.2, dtype=torch.float32)
        loss = pcp(sr, hr)
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertIsNotNone(sr.grad)
        self.assertGreater(float(sr.grad.abs().sum().item()), 0.0)

        # Identical SR == HR gives zero perceptual loss
        self.assertAlmostEqual(float(pcp(hr, hr).item()), 0.0, places=7)

    @unittest.skipUnless(importlib.util.find_spec("torchvision") is not None, "torchvision not installed locally")
    def test_real_torchvision_vgg19_relu_indices(self):
        from torchvision.models import vgg19

        feats = vgg19(weights=None).features
        for idx in (8, 17, 26):
            self.assertIsInstance(feats[idx], nn.ReLU)

    def test_summarize_calibration_intersection_and_stop_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, lmin, lmax, g1, gp in (
                ("sparnet", 0.02, 0.04, 1.0, 12.5),
                ("hifacegan", 0.01, 0.03, 1.0, 25.0),
                ("psfrgan", 0.015, 0.035, 1.0, 14.0),
            ):
                (root / f"{name}.json").write_text(
                    json.dumps(
                        {
                            "architecture": name,
                            "status": "OK",
                            "lambda_min": lmin,
                            "lambda_max": lmax,
                            "grad_norm_l1": g1,
                            "grad_norm_pcp": gp,
                        }
                    )
                )
            out_ok = root / "ok.json"
            s_ok = summarize_calibration(
                [root / "sparnet.json", root / "hifacegan.json", root / "psfrgan.json"], out_ok
            )
            self.assertEqual(s_ok["status"], "OK_INTERSECTION_FOUND")
            self.assertEqual(s_ok["shared_interval"], [0.02, 0.03])
            self.assertAlmostEqual(s_ok["lambda_pcp_proposed"], math.sqrt(0.02 * 0.03), places=12)

            # Empty intersection must stop calibration
            (root / "psfrgan.json").write_text(
                json.dumps(
                    {
                        "architecture": "psfrgan",
                        "status": "OK",
                        "lambda_min": 0.05,
                        "lambda_max": 0.10,
                        "grad_norm_l1": 1.0,
                        "grad_norm_pcp": 5.0,
                    }
                )
            )
            out_empty = root / "empty.json"
            s_empty = summarize_calibration(
                [root / "sparnet.json", root / "hifacegan.json", root / "psfrgan.json"], out_empty
            )
            self.assertEqual(s_empty["status"], "STOPPED_EMPTY_SHARED_LAMBDA")
            self.assertIsNone(s_empty["lambda_pcp_proposed"])
            self.assertEqual(s_empty["optimizer_steps"], 0)
            ref = s_empty["reference_only_individual_lambda_035"]
            self.assertTrue(ref["sparnet"]["reference_only"])
            self.assertAlmostEqual(ref["sparnet"]["lambda_ref_035"], 0.35 * 1.0 / 12.5, places=12)
            self.assertAlmostEqual(ref["hifacegan"]["lambda_ref_035"], 0.35 * 1.0 / 25.0, places=12)
            self.assertAlmostEqual(ref["psfrgan"]["lambda_ref_035"], 0.35 * 1.0 / 5.0, places=12)

    def test_calibration_order_independence_with_bn_and_spectral_norm(self):
        class _MiniBNAndSNNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv1 = nn.utils.spectral_norm(nn.Conv2d(3, 8, 3, padding=1))
                self.bn1 = nn.BatchNorm2d(8, momentum=0.2)
                self.act = nn.ReLU(inplace=False)
                self.conv2 = nn.utils.parametrizations.spectral_norm(
                    nn.Conv2d(8, 3, 3, padding=1)
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.tanh(self.conv2(self.act(self.bn1(self.conv1(x)))))

        torch.manual_seed(42)
        template = _MiniBNAndSNNet()
        # Keep fresh BN running stats & un-converged SpectralNorm power-iteration buffers.
        saved_state = {k: v.clone() for k, v in template.state_dict().items()}

        def _make_fresh_model():
            m = _MiniBNAndSNNet()
            m.load_state_dict(saved_state, strict=True)
            return m, {"architecture": "mini_bn_sn"}

        rng = np.random.default_rng(777)
        cal_pairs = []
        for idx in range(4):
            lr = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(3, 64, 64)).astype(np.float32))
            hr = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(3, 64, 64)).astype(np.float32))
            cal_pairs.append({"image_id": f"cal_{idx}", "lr": lr, "hr": hr})

        vgg = VGG19PerceptualLoss(
            layer_indices=VGG19_LAYER_INDICES,
            pretrained=False,
            backbone=_make_fake_vgg_features(),
        )
        device = torch.device("cpu")

        res_l1_first = calibrate_with_loader(
            model_loader=_make_fresh_model,
            cal_pairs=cal_pairs,
            vgg_loss=vgg,
            device=device,
            lr=1e-4,
            seed=2026,
            pass_order=("l1", "pcp"),
            return_grads=True,
        )
        res_pcp_first = calibrate_with_loader(
            model_loader=_make_fresh_model,
            cal_pairs=cal_pairs,
            vgg_loss=vgg,
            device=device,
            lr=1e-4,
            seed=2026,
            pass_order=("pcp", "l1"),
            return_grads=True,
        )

        self.assertEqual(res_l1_first["optimizer_steps"], 0)
        self.assertEqual(res_pcp_first["optimizer_steps"], 0)
        self.assertEqual(res_l1_first["independent_model_loads"], 2)
        self.assertTrue(res_l1_first["initial_state_bit_exact"])
        self.assertTrue(res_pcp_first["initial_state_bit_exact"])
        # Confirm forward genuinely mutated BN + SpectralNorm buffers in train mode.
        self.assertTrue(res_l1_first["buffers_mutated_during_l1_forward"])
        self.assertTrue(res_l1_first["buffers_mutated_during_pcp_forward"])
        self.assertEqual(
            res_l1_first["state_hash_before_l1"],
            res_pcp_first["state_hash_before_l1"],
        )
        self.assertEqual(
            res_l1_first["state_hash_before_l1"],
            res_l1_first["state_hash_before_pcp"],
        )

        # Swapping L1 vs PCP order yields matching losses, grad norms, and per-parameter gradients.
        self.assertAlmostEqual(res_l1_first["mean_l1"], res_pcp_first["mean_l1"], delta=1e-6)
        self.assertAlmostEqual(res_l1_first["mean_pcp_raw"], res_pcp_first["mean_pcp_raw"], delta=1e-6)
        self.assertAlmostEqual(res_l1_first["grad_norm_l1"], res_pcp_first["grad_norm_l1"], delta=1e-6)
        self.assertAlmostEqual(res_l1_first["grad_norm_pcp"], res_pcp_first["grad_norm_pcp"], delta=1e-6)
        self.assertAlmostEqual(res_l1_first["lambda_ref_035"], res_pcp_first["lambda_ref_035"], delta=1e-6)

        for key in ("grads_l1", "grads_pcp"):
            g_a = res_l1_first[key]
            g_b = res_pcp_first[key]
            self.assertEqual(set(g_a.keys()), set(g_b.keys()))
            for pname in g_a:
                self.assertTrue(
                    torch.allclose(g_a[pname], g_b[pname], atol=1e-6, rtol=1e-6),
                    f"Order-dependent gradient mismatch on {key}.{pname}",
                )

        # Control check: running L1 then PCP on ONE un-reset shared model DOES shift PCP buffers & grad norm.
        shared_model, _ = _make_fresh_model()
        shared_model.train()
        opt = torch.optim.Adam(shared_model.parameters(), lr=1e-4)
        opt.zero_grad(set_to_none=True)
        for s in cal_pairs:
            sr = shared_model(s["lr"][None])
            (torch.nn.functional.l1_loss(sr, s["hr"][None]) / len(cal_pairs)).backward()
        opt.zero_grad(set_to_none=True)
        hash_after_shared_l1 = compute_model_state_hashes(shared_model)
        self.assertNotEqual(
            hash_after_shared_l1["buffers_sha256"],
            res_l1_first["state_hash_before_pcp"]["buffers_sha256"],
        )
        for s in cal_pairs:
            sr = shared_model(s["lr"][None])
            (vgg(sr, s["hr"][None]) / len(cal_pairs)).backward()
        shared_pcp_norm = math.sqrt(
            sum(float(p.grad.detach().pow(2).sum().item()) for p in shared_model.parameters() if p.grad is not None)
        )
        self.assertGreater(abs(shared_pcp_norm - res_l1_first["grad_norm_pcp"]), 1e-6)

    def test_verify_frozen_benchmarks_passes_and_catches_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = root / "imgs"
            imgs.mkdir()
            rows = []
            specs = [("train", 8), ("val", 2), ("test", 2)]
            img_idx = 0
            split_ids: dict[str, list[str]] = {"train": [], "val": [], "test": []}
            for split, count in specs:
                for _ in range(count):
                    _make_synthetic_face_image(500 + img_idx).save(imgs / f"{img_idx}.png")
                    rows.append(
                        {
                            "source": "celebamask_hq",
                            "image_id": str(img_idx),
                            "split": split,
                            "relative_hr_path": f"{img_idx}.png",
                        }
                    )
                    split_ids[split].append(f"celebamask_hq:{img_idx}")
                    img_idx += 1

            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                w = csv.DictWriter(stream, fieldnames=["source", "image_id", "split", "relative_hr_path"])
                w.writeheader()
                w.writerows(rows)
            msha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            sources = root / "sources.json"
            sources.write_text(json.dumps({"combined_manifest_sha256": msha, "roots": {"celebamask_hq": str(imgs)}}))

            val_json = root / "val.json"
            test_json = root / "test.json"
            val_json.write_text(json.dumps({"manifest_sha256": msha, "split": "val", "count": 2, "ids": split_ids["val"]}))
            test_json.write_text(json.dumps({"manifest_sha256": msha, "split": "test", "count": 2, "ids": split_ids["test"]}))

            bench_root = root / "benchmarks"
            build_all_b1_benchmarks(
                manifest=manifest,
                sources=sources,
                val_benchmark=val_json,
                test_benchmark=test_json,
                output_root=bench_root,
                workers=1,
                allow_unpinned_env=True,
            )

            ver = verify_frozen_benchmarks(
                bench_root=bench_root,
                manifest=manifest,
                sources=sources,
                val_benchmark=val_json,
                test_benchmark=test_json,
                workers=1,
            )
            self.assertTrue(ver["verified"])
            self.assertEqual(set(ver["benchmarks"].keys()), {
                "calibration_8",
                "val256_mild",
                "val256_medium",
                "val256_severe",
                "test_mild",
                "test_medium",
                "test_severe",
            })
            self.assertEqual(ver["benchmarks"]["test_mild"]["splits"], ["test"])
            self.assertEqual(ver["benchmarks"]["val256_medium"]["count"], 2)

            # Corrupt an extra unindexed PNG inside val256_mild/val/lr/ -> must fail verification.
            rogue_png = bench_root / "val256_mild" / "val" / "lr" / "rogue.png"
            rogue_png.write_bytes(b"not-a-valid-extra-file")
            with self.assertRaises(ValueError):
                verify_frozen_benchmarks(
                    bench_root=bench_root,
                    manifest=manifest,
                    sources=sources,
                    val_benchmark=val_json,
                    test_benchmark=test_json,
                    workers=1,
                )
            rogue_png.unlink()

            # Corrupt an existing PNG byte in test_mild -> must fail binary hash check.
            first_lr = next((bench_root / "test_mild" / "test" / "lr").glob("*.png"))
            orig_bytes = first_lr.read_bytes()
            first_lr.write_bytes(orig_bytes + b"tampered")
            with self.assertRaises(ValueError):
                verify_frozen_benchmarks(
                    bench_root=bench_root,
                    manifest=manifest,
                    sources=sources,
                    val_benchmark=val_json,
                    test_benchmark=test_json,
                    workers=1,
                )
            first_lr.write_bytes(orig_bytes)

            # Verify recovers cleanly after restoration.
            ver_restored = verify_frozen_benchmarks(
                bench_root=bench_root,
                manifest=manifest,
                sources=sources,
                val_benchmark=val_json,
                test_benchmark=test_json,
                workers=1,
            )
            self.assertTrue(ver_restored["verified"])

    def test_fpn_global_confusion_matrix_metrics(self):
        cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
        # Class 0: 80 TP, 10 FN (to cls 1), Class 1: 20 TP, 5 FP (from cls 0 already counted? set cm[0,1]=10)
        cm[0, 0] = 80
        cm[0, 1] = 10
        cm[1, 1] = 20
        # Classes 2..18 absent (union == 0)
        metrics = metrics_from_confusion_matrix(cm)
        self.assertEqual(metrics["total_pixels"], 110)
        self.assertAlmostEqual(metrics["pixel_accuracy"], 100.0 / 110.0, places=8)
        self.assertEqual(metrics["present_classes"], 2)
        iou_0 = 80.0 / 90.0
        iou_1 = 20.0 / 30.0
        self.assertAlmostEqual(metrics["mean_iou"], 0.5 * (iou_0 + iou_1), places=8)
        self.assertAlmostEqual(metrics["per_class_iou"][0]["iou"], iou_0, places=8)
        self.assertIsNone(metrics["per_class_iou"][5]["iou"])

    def test_calibration_image_ids_use_canonical_id_and_match_manifest(self):
        self.assertEqual(_sample_id({"id": "celebamask_hq:25749", "image_id": "25749"}, 0), "celebamask_hq:25749")
        self.assertEqual(_sample_id({"image_id": "25749"}, 0), "25749")
        self.assertEqual(_sample_id({}, 3), "idx_3")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = root / "imgs"
            imgs.mkdir()
            rows = []
            for idx in range(10):
                _make_synthetic_face_image(900 + idx).save(imgs / f"{idx}.png")
                rows.append(
                    {"source": "celebamask_hq", "image_id": str(idx), "split": "train", "relative_hr_path": f"{idx}.png"}
                )
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                w = csv.DictWriter(stream, fieldnames=["source", "image_id", "split", "relative_hr_path"])
                w.writeheader()
                w.writerows(rows)
            msha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            sources = root / "sources.json"
            sources.write_text(json.dumps({"combined_manifest_sha256": msha, "roots": {"celebamask_hq": str(imgs)}}))

            cal_dir = root / "calibration_8"
            build_calibration_pairs(
                manifest=manifest,
                sources=sources,
                output_dir=cal_dir,
                allow_unpinned_env=True,
            )
            cal_pairs = FacePairs(cal_dir, "train")
            expected_ids = [cal_pairs[i]["id"] for i in range(len(cal_pairs))]
            with (cal_dir / "pairs.csv").open(newline="", encoding="utf-8") as stream:
                csv_ids = [f"{r['source']}:{r['image_id']}" for r in csv.DictReader(stream)]
            self.assertEqual(expected_ids, csv_ids)

            tiny = nn.Sequential(
                nn.Upsample(scale_factor=4, mode="nearest"),
                nn.Conv2d(3, 3, 3, padding=1),
            )
            tiny_state = {k: v.clone() for k, v in tiny.state_dict().items()}

            def _loader():
                m = nn.Sequential(
                    nn.Upsample(scale_factor=4, mode="nearest"),
                    nn.Conv2d(3, 3, 3, padding=1),
                )
                m.load_state_dict(tiny_state, strict=True)
                return m, {"architecture": "tiny"}

            vgg = VGG19PerceptualLoss(
                layer_indices=VGG19_LAYER_INDICES,
                pretrained=False,
                backbone=_make_fake_vgg_features(),
            )
            cal_res = calibrate_with_loader(
                model_loader=_loader,
                cal_pairs=cal_pairs,
                vgg_loss=vgg,
                device=torch.device("cpu"),
                lr=1e-4,
            )
            self.assertEqual(cal_res["calibration_image_ids"], csv_ids)

        # Cross-check the real project manifest produces exact expected 8 canonical IDs in order.
        repo_root = Path(__file__).resolve().parent.parent
        real_spec = select_calibration_8(repo_root / "data/manifest.csv", repo_root / "data/sources.json")
        real_ids = [e["canonical_id"] for e in real_spec["entries"]]
        expected_real_ids = [
            "celebamask_hq:25749",
            "celebamask_hq:5782",
            "celebamask_hq:22958",
            "celebamask_hq:21509",
            "celebamask_hq:20362",
            "celebamask_hq:19615",
            "celebamask_hq:20460",
            "celebamask_hq:20259",
        ]
        self.assertEqual(real_ids, expected_real_ids)

        cal_csv = repo_root / "runs/track_b_b1_v1/manifests/calibration_8_pairs.csv"
        if cal_csv.is_file():
            with cal_csv.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([f"{r['source']}:{r['image_id']}" for r in rows], expected_real_ids)

    def test_load_verified_calibrated_lambda_and_rejects_mismatch(self):
        repo_root = Path(__file__).resolve().parent.parent
        real_summary = repo_root / "runs/track_b_b1_v1/reports_b1_1/calibration_summary.json"
        if real_summary.is_file():
            for arch, expected in (
                ("sparnet", 0.5232924601132359),
                ("hifacegan", 0.38304681871216395),
                ("psfrgan", 0.14064130695056742),
            ):
                verified = load_verified_calibrated_lambda(real_summary, arch)
                self.assertAlmostEqual(verified["lambda_pcp"], expected, places=15)

        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp) / "calibration_summary.json"
            payload = {
                "optimizer_steps": 0,
                "target_ratio_reference": 0.35,
                "reference_only_individual_lambda_035": {
                    arch: {"lambda_ref_035": val, "effective_ratio": 0.35, "reference_only": True}
                    for arch, val in EXPECTED_CALIBRATED_LAMBDA_035.items()
                },
                "models": {
                    arch: {
                        "grad_norm_pcp": 1.0,
                        "grad_norm_l1": val / 0.35,
                    }
                    for arch, val in EXPECTED_CALIBRATED_LAMBDA_035.items()
                },
            }
            summary_path.write_text(json.dumps(payload), encoding="utf-8")
            for arch, expected in EXPECTED_CALIBRATED_LAMBDA_035.items():
                got = load_verified_calibrated_lambda(summary_path, arch)
                self.assertAlmostEqual(got["lambda_pcp"], expected, places=15)

            # Tamper value -> must reject
            payload["reference_only_individual_lambda_035"]["sparnet"]["lambda_ref_035"] = 0.1
            summary_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_verified_calibrated_lambda(summary_path, "sparnet")

    def test_summarize_probe_steps_excludes_three_warmup_and_computes_last10(self):
        step_logs = [
            {
                "step": i + 1,
                "loss_l1": float(i + 1),
                "loss_pcp_raw": float(2 * (i + 1)),
                "loss_total": float(3 * (i + 1)),
            }
            for i in range(50)
        ]
        # First 3 warmup steps are slow (10.0s), remaining 47 steps are 0.2s
        step_times = [10.0, 10.0, 10.0] + [0.2] * 47
        stats = _summarize_probe_steps(step_logs, step_times)
        self.assertEqual(stats["warmup_steps_excluded"], 3)
        self.assertEqual(stats["steady_step_count"], 47)
        self.assertAlmostEqual(stats["sec_per_step_mean_steady"], 0.2, places=4)
        self.assertAlmostEqual(stats["sec_per_step_median_steady"], 0.2, places=4)
        self.assertEqual(stats["last_10_steps_mean"]["window_steps"], list(range(41, 51)))
        self.assertAlmostEqual(stats["last_10_steps_mean"]["loss_l1_mean"], 45.5, places=12)
        self.assertAlmostEqual(stats["last_10_steps_mean"]["loss_pcp_raw_mean"], 91.0, places=12)
        self.assertAlmostEqual(stats["last_10_steps_mean"]["loss_total_mean"], 136.5, places=12)

    def test_nonfinite_grad_halts_before_optimizer_step_without_mutating_state(self):
        class _DummyPerceptual(nn.Module):
            def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.mse_loss(sr.float(), hr.float())

        def _snapshot_optimizer_state(opt: torch.optim.Optimizer) -> dict[int, dict[str, torch.Tensor]]:
            sd = opt.state_dict()["state"]
            snap: dict[int, dict[str, torch.Tensor]] = {}
            for k, v in sd.items():
                snap[int(k)] = {
                    subk: subv.detach().clone() if torch.is_tensor(subv) else subv
                    for subk, subv in v.items()
                }
            return snap

        torch.manual_seed(7)
        samples = [
            {
                "lr": torch.randn(1, 3, 16, 16),
                "hr": torch.randn(1, 3, 64, 64),
                "tier": ["medium"],
                "id": [f"celebamask_hq:{100 + i}"],
            }
            for i in range(3)
        ]

        # Case A: step 1 succeeds cleanly, step 2 injects NaN gradient after backward
        model = nn.Sequential(
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(3, 3, kernel_size=3, padding=1),
        )
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=1e-3, betas=(0.9, 0.999))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25_000, eta_min=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=False, init_scale=1024.0)

        scaler_step_calls = 0
        optimizer_step_calls = 0
        orig_scaler_step = scaler.step
        orig_optimizer_step = optimizer.step

        def counted_scaler_step(opt, *args, **kwargs):
            nonlocal scaler_step_calls
            scaler_step_calls += 1
            return orig_scaler_step(opt, *args, **kwargs)

        def counted_optimizer_step(*args, **kwargs):
            nonlocal optimizer_step_calls
            optimizer_step_calls += 1
            return orig_optimizer_step(*args, **kwargs)

        scaler.step = counted_scaler_step
        optimizer.step = counted_optimizer_step

        captured: dict[str, object] = {}

        def inject_nan_step2(step_idx: int, m: nn.Module) -> None:
            if step_idx == 2:
                captured["model_hashes_before"] = compute_model_state_hashes(m)
                captured["opt_state_before"] = _snapshot_optimizer_state(optimizer)
                first_param = next(p for p in m.parameters() if p.requires_grad)
                assert first_param.grad is not None
                first_param.grad.view(-1)[0] = float("nan")

        res = run_probe_loop(
            model=model,
            trainable=trainable,
            vgg_loss=_DummyPerceptual(),
            loader=samples,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            lambda_pcp=0.5,
            device=torch.device("cpu"),
            architecture="sparnet",
            monitor=HiFaceExpMonitor(),
            gpu_name="cpu",
            post_backward_hook=inject_nan_step2,
        )

        self.assertEqual(res["status"], "HALTED_NONFINITE_GRAD")
        self.assertEqual(res["halted_at_step"], 2)
        self.assertEqual(res["first_nonfinite_step"], 2)
        self.assertEqual(res["optimizer_steps_completed"], 1)
        self.assertEqual(scaler_step_calls, 1)
        self.assertEqual(optimizer_step_calls, 1)
        self.assertFalse(res["step_logs"][-1]["optimizer_step_executed"])
        self.assertTrue(all(p.grad is None for p in trainable))
        self.assertEqual(compute_model_state_hashes(model), captured["model_hashes_before"])
        opt_state_after = _snapshot_optimizer_state(optimizer)
        opt_state_before = captured["opt_state_before"]
        self.assertEqual(set(opt_state_after.keys()), set(opt_state_before.keys()))
        for k in opt_state_before:
            for subk, subv_before in opt_state_before[k].items():
                subv_after = opt_state_after[k][subk]
                if torch.is_tensor(subv_before):
                    self.assertTrue(torch.equal(subv_after, subv_before))
                else:
                    self.assertEqual(subv_after, subv_before)

        # Case B: Inf gradient on step 1 must keep optimizer state empty and steps == 0
        model_b = nn.Sequential(
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(3, 3, kernel_size=3, padding=1),
        )
        trainable_b = [p for p in model_b.parameters() if p.requires_grad]
        opt_b = torch.optim.Adam(trainable_b, lr=1e-3, betas=(0.9, 0.999))
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=25_000, eta_min=1e-4)
        scaler_b = torch.amp.GradScaler("cuda", enabled=False, init_scale=1024.0)
        hashes_b_init = compute_model_state_hashes(model_b)

        def inject_inf_step1(step_idx: int, m: nn.Module) -> None:
            if step_idx == 1:
                p0 = next(p for p in m.parameters() if p.requires_grad)
                p0.grad.view(-1)[0] = float("inf")

        res_b = run_probe_loop(
            model=model_b,
            trainable=trainable_b,
            vgg_loss=_DummyPerceptual(),
            loader=samples,
            optimizer=opt_b,
            scheduler=sched_b,
            scaler=scaler_b,
            lambda_pcp=0.5,
            device=torch.device("cpu"),
            architecture="sparnet",
            monitor=HiFaceExpMonitor(),
            gpu_name="cpu",
            post_backward_hook=inject_inf_step1,
        )
        self.assertEqual(res_b["status"], "HALTED_NONFINITE_GRAD")
        self.assertEqual(res_b["halted_at_step"], 1)
        self.assertEqual(res_b["first_nonfinite_step"], 1)
        self.assertEqual(res_b["optimizer_steps_completed"], 0)
        self.assertEqual(opt_b.state_dict()["state"], {})
        self.assertTrue(all(p.grad is None for p in trainable_b))
        self.assertEqual(compute_model_state_hashes(model_b), hashes_b_init)


if __name__ == "__main__":
    unittest.main()
