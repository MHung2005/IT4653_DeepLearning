"""Diagnose HiFaceGAN dark-region brightening bug and test BatchNorm stats recalibration.

Strict constraints:
- Does NOT touch test_* or modify any official B3 checkpoints or B4 results.
- Uses ONLY split='train' (fixed 512-image subset with Track B degradation) to recalibrate
  BatchNorm running_mean/running_var on a COPY of HiFaceGAN 25k, keeping ALL weights and
  spectral_norm buffers bit-exact unchanged.
- Evaluates on val256_{mild,medium,severe} (256 images/tier) under exact B2 FP32 protocol.
- Outputs visual comparison grids on the exact 2 B2 validation IDs (celebamask_hq:4246, 15585).
"""

from __future__ import annotations

import modal

CODE_ARCHIVE = "artifacts/face_sr_code.zip"
OUTPUT_RUN = "deep_learning_face_sr/track_b_hifacegan_bn_diag_v1"

B1_BENCHMARKS_ROOT = "/runs/deep_learning_face_sr/track_b_b1_v1/benchmarks"
B2_VIS_IDS_JSON = "/runs/deep_learning_face_sr/track_b_b2_v1/visuals/selected_val_ids.json"
HIFACE_TRACK_A_10K = "/runs/deep_learning_face_sr/hifacegan_stable_gate_v2/hifacegan/latest.pt"
HIFACE_TRACK_A_10K_SHA = "962d310bfb2ded572bf499a6c4e8169b3744d619b24067df3a7f442f3b0fefab"
HIFACE_TRACK_B_25K = "/runs/deep_learning_face_sr/track_b_b3_v1/hifacegan/best.pt"
HIFACE_TRACK_B_25K_SHA = "27ba110970a9087337eb85579fb056241e578b7c6bba5b0927ed65a5527dac98"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "numpy==1.26.4",
        "pillow==12.3.0",
        "lpips==0.1.4",
    )
    .run_commands('python -c "import lpips; lpips.LPIPS(net=\'alex\', version=\'0.1\')"')
    .add_local_file(CODE_ARCHIVE, "/root/face_sr_code.zip")
)

app = modal.App("deep-face-sr-hifacegan-bn-diag")
data_volume = modal.Volume.from_name("face-sr-data-v2")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")


def _extract_code(project_dir: str = "/root/face_sr_project"):
    import os
    import shutil
    import sys
    import zipfile
    from pathlib import Path

    project = Path(project_dir)
    if project.exists():
        shutil.rmtree(project)
    project.mkdir(parents=True)
    with zipfile.ZipFile("/root/face_sr_code.zip") as archive:
        archive.extractall(project)
    os.chdir(project)
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return project


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={
        "/source": data_volume.with_mount_options(read_only=True),
        "/runs": runs_volume,
    },
)
def run_hifacegan_bn_diagnostic(recal_samples: int = 512, recal_batch_size: int = 4) -> dict:
    import hashlib
    import json
    import statistics
    import time
    from pathlib import Path

    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image, ImageDraw, ImageFont
    from torch.utils.data import DataLoader, Subset

    runs_volume.reload()
    _extract_code()

    from face_sr.evaluation import evaluate_sample, rgb_image
    from face_sr.hifacegan import make_hifacegan
    from face_sr.metrics import dark_brightness_metrics, make_lpips_metric
    from face_sr.pairs import FacePairs
    from face_sr.track_b_pairs import TrackBSourcePairs, epoch_permutation

    def sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def save_comparison_grid(
        rows_data: list[dict],
        col_specs: list[tuple[str, str]],
        out_path: Path,
        tile_size: int = 384,
    ) -> None:
        pad = 12
        header_h = 44
        label_h = 38
        row_label_w = 180
        ncols = len(col_specs)
        nrows = len(rows_data)
        w = row_label_w + ncols * tile_size + (ncols + 1) * pad
        h = header_h + nrows * (tile_size + label_h + pad) + pad
        canvas = Image.new("RGB", (w, h), (20, 20, 24))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        for c_idx, (_, title) in enumerate(col_specs):
            x = row_label_w + pad + c_idx * (tile_size + pad)
            draw.text((x + 6, 14), title, fill=(240, 240, 245), font=font)

        for r_idx, row in enumerate(rows_data):
            y0 = header_h + r_idx * (tile_size + label_h + pad)
            row_title = f"{row['id']}\n{row['tier']}"
            draw.text((10, y0 + tile_size // 2 - 12), row_title, fill=(230, 230, 235), font=font)
            for c_idx, (key, _) in enumerate(col_specs):
                x = row_label_w + pad + c_idx * (tile_size + pad)
                im = row["images"][key].resize((tile_size, tile_size), Image.Resampling.BICUBIC)
                canvas.paste(im, (x, y0))
                cap = row["captions"].get(key, "")
                draw.text((x + 4, y0 + tile_size + 4), cap, fill=(220, 225, 230), font=font)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path)

    device = torch.device("cuda")
    out_dir = Path("/runs") / OUTPUT_RUN
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify locked source checkpoints (read-only!)
    sha_10k = sha256_file(Path(HIFACE_TRACK_A_10K))
    sha_25k = sha256_file(Path(HIFACE_TRACK_B_25K))
    if sha_10k != HIFACE_TRACK_A_10K_SHA:
        raise ValueError(f"Track A 10k SHA mismatch: {sha_10k}")
    if sha_25k != HIFACE_TRACK_B_25K_SHA:
        raise ValueError(f"Track B 25k SHA mismatch: {sha_25k}")

    vis_ids_payload = json.loads(Path(B2_VIS_IDS_JSON).read_text(encoding="utf-8"))
    vis_ids = list(vis_ids_payload["ids"])
    print(f"Using exact B2 validation IDs: {vis_ids}", flush=True)

    upstream = None
    lpips_metric = make_lpips_metric(net="alex", version="0.1", device=device)

    # Load Track A 10k
    ckpt_10k = torch.load(HIFACE_TRACK_A_10K, map_location="cpu", weights_only=False)
    model_10k = make_hifacegan(upstream, **ckpt_10k["identity"]["model_args"])
    model_10k.load_state_dict(ckpt_10k["model_state"])
    model_10k.to(device).eval()

    # Load Track B 25k (original)
    ckpt_25k = torch.load(HIFACE_TRACK_B_25K, map_location="cpu", weights_only=False)
    model_25k = make_hifacegan(upstream, **ckpt_25k["identity"]["model_args"])
    model_25k.load_state_dict(ckpt_25k["model_state"])
    model_25k.to(device).eval()

    VAL_TIERS = ("val256_mild", "val256_medium", "val256_severe")

    # Helper to evaluate a model on all 3 val256 tiers + capture the 2 vis IDs
    def eval_on_val256(model: nn.Module | None, tag: str) -> tuple[dict, dict]:
        per_tier = {}
        vis_captures = {}  # (tier, id) -> {img, psnr, ssim, lpips, dark}
        for tier_name in VAL_TIERS:
            ds = FacePairs(Path(B1_BENCHMARKS_ROOT) / tier_name, split="val")
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
            psnrs, ssims, lpipss = [], [], []
            g_dys, d02_dys, d02_abs, dp20_dys, d02_preds, d02_hrs = [], [], [], [], [], []
            with torch.inference_mode():
                for sample in loader:
                    sid = str(sample["id"][0])
                    scored = evaluate_sample(
                        sample["lr"][0], sample["hr"][0], model=model, device=device,
                        sample_id=f"{tier_name} {sid}", lpips_metric=lpips_metric,
                        non_blocking=True,
                    )
                    p_val = scored.metrics["psnr_rgb"]
                    s_val = scored.metrics["ssim_rgb"]
                    l_val = scored.metrics["lpips"]
                    dm = dark_brightness_metrics(scored.prediction, scored.target)

                    psnrs.append(p_val)
                    ssims.append(s_val)
                    lpipss.append(l_val)
                    g_dys.append(dm["global_dy"])
                    if not np.isnan(dm["dark_lt02_dy"]):
                        d02_dys.append(dm["dark_lt02_dy"])
                        d02_abs.append(dm["dark_lt02_abs_dy"])
                        d02_preds.append(dm["dark_lt02_pred_mean"])
                        d02_hrs.append(dm["dark_lt02_hr_mean"])
                    dp20_dys.append(dm["dark_p20_dy"])

                    if sid in vis_ids:
                        vis_captures[(tier_name, sid)] = {
                            "pred_pil": rgb_image(scored.prediction),
                            "hr_pil": rgb_image(scored.target),
                            "psnr": p_val,
                            "ssim": s_val,
                            "lpips": l_val,
                            "dark": dm,
                        }

            per_tier[tier_name] = {
                "count": len(psnrs),
                "psnr_rgb_mean": float(statistics.fmean(psnrs)),
                "ssim_rgb_mean": float(statistics.fmean(ssims)),
                "lpips_mean": float(statistics.fmean(lpipss)),
                "global_dy_mean": float(statistics.fmean(g_dys)),
                "global_dy_255_mean": float(statistics.fmean(g_dys)) * 255.0,
                "dark_lt02_dy_mean": float(statistics.fmean(d02_dys)),
                "dark_lt02_dy_255_mean": float(statistics.fmean(d02_dys)) * 255.0,
                "dark_lt02_abs_dy_mean": float(statistics.fmean(d02_abs)),
                "dark_lt02_pred_mean": float(statistics.fmean(d02_preds)),
                "dark_lt02_hr_mean": float(statistics.fmean(d02_hrs)),
                "dark_p20_dy_mean": float(statistics.fmean(dp20_dys)),
                "dark_p20_dy_255_mean": float(statistics.fmean(dp20_dys)) * 255.0,
            }
            print(
                f"[{tag} | {tier_name}] PSNR={per_tier[tier_name]['psnr_rgb_mean']:.4f}, "
                f"SSIM={per_tier[tier_name]['ssim_rgb_mean']:.4f}, LPIPS={per_tier[tier_name]['lpips_mean']:.4f}, "
                f"dark<0.2 dY={per_tier[tier_name]['dark_lt02_dy_mean']:+.4f} ({per_tier[tier_name]['dark_lt02_dy_255_mean']:+.1f}/255)",
                flush=True,
            )

        macro = {
            "psnr_rgb_mean": float(statistics.fmean(per_tier[t]["psnr_rgb_mean"] for t in VAL_TIERS)),
            "ssim_rgb_mean": float(statistics.fmean(per_tier[t]["ssim_rgb_mean"] for t in VAL_TIERS)),
            "lpips_mean": float(statistics.fmean(per_tier[t]["lpips_mean"] for t in VAL_TIERS)),
            "global_dy_mean": float(statistics.fmean(per_tier[t]["global_dy_mean"] for t in VAL_TIERS)),
            "global_dy_255_mean": float(statistics.fmean(per_tier[t]["global_dy_255_mean"] for t in VAL_TIERS)),
            "dark_lt02_dy_mean": float(statistics.fmean(per_tier[t]["dark_lt02_dy_mean"] for t in VAL_TIERS)),
            "dark_lt02_dy_255_mean": float(statistics.fmean(per_tier[t]["dark_lt02_dy_255_mean"] for t in VAL_TIERS)),
            "dark_p20_dy_mean": float(statistics.fmean(per_tier[t]["dark_p20_dy_mean"] for t in VAL_TIERS)),
            "dark_p20_dy_255_mean": float(statistics.fmean(per_tier[t]["dark_p20_dy_255_mean"] for t in VAL_TIERS)),
        }
        return {"per_tier": per_tier, "macro_mean": macro}, vis_captures

    # Capture Bicubic & Track A 10k on the 2 vis IDs (and full val256 for complete baseline)
    print("[1/4] Evaluating Bicubic & HiFaceGAN Track A 10k on val256...", flush=True)
    bic_res, bic_vis = eval_on_val256(None, "bicubic")
    h10_res, h10_vis = eval_on_val256(model_10k, "hifacegan_10k")
    del model_10k
    torch.cuda.empty_cache()

    print("[2/4] Evaluating HiFaceGAN Track B 25k (Original) on val256...", flush=True)
    h25_orig_res, h25_orig_vis = eval_on_val256(model_25k, "hifacegan_25k_orig")

    # Build Grid #1 (before BN recalibration): Bicubic | Track A 10k | Track B 25k | HR
    rows_before = []
    for sid in vis_ids:
        for tier_name in VAL_TIERS:
            b = bic_vis[(tier_name, sid)]
            a = h10_vis[(tier_name, sid)]
            o = h25_orig_vis[(tier_name, sid)]
            rows_before.append({
                "id": sid,
                "tier": tier_name,
                "images": {
                    "bicubic": b["pred_pil"],
                    "h10k": a["pred_pil"],
                    "h25k_orig": o["pred_pil"],
                    "hr": o["hr_pil"],
                },
                "captions": {
                    "bicubic": f"PSNR {b['psnr']:.2f} | LPIPS {b['lpips']:.3f} | dY_dark {b['dark']['dark_lt02_dy']:+.3f}",
                    "h10k": f"PSNR {a['psnr']:.2f} | LPIPS {a['lpips']:.3f} | dY_dark {a['dark']['dark_lt02_dy']:+.3f}",
                    "h25k_orig": f"PSNR {o['psnr']:.2f} | LPIPS {o['lpips']:.3f} | dY_dark {o['dark']['dark_lt02_dy']:+.3f}",
                    "hr": f"HR (dark<0.2 mean Y={o['dark']['dark_lt02_hr_mean']:.3f})",
                },
            })
    save_comparison_grid(
        rows_before,
        [
            ("bicubic", "Bicubic"),
            ("h10k", "HiFaceGAN Track A 10k"),
            ("h25k_orig", "HiFaceGAN Track B 25k (Orig)"),
            ("hr", "HR Ground Truth"),
        ],
        out_dir / "grid_b2_ids_before_bn_recal.png",
    )

    # 3. Copy Track B 25k checkpoint and recalibrate ONLY BatchNorm stats on fixed train subset
    print(f"[3/4] Recalibrating BatchNorm stats on fixed {recal_samples}-image train subset (bs={recal_batch_size})...", flush=True)
    model_recal = make_hifacegan(upstream, **ckpt_25k["identity"]["model_args"])
    model_recal.load_state_dict(ckpt_25k["model_state"])
    model_recal.to(device).eval()

    # Snapshot all parameters and all non-BN buffers before recalibration
    bn_modules = [m for m in model_recal.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    bn_buffer_keys = set()
    for mod_name, mod in model_recal.named_modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            prefix = f"{mod_name}." if mod_name else ""
            for bname in ("running_mean", "running_var", "num_batches_tracked"):
                bn_buffer_keys.add(f"{prefix}{bname}")

    pre_state = {k: v.detach().cpu().clone() for k, v in model_recal.state_dict().items()}
    print(f"Found {len(bn_modules)} BatchNorm layers ({len(bn_buffer_keys)} BN stat buffers).", flush=True)

    # Build fixed deterministic train subset with Track B degradation (split='train', base_seed=202611, epoch=0)
    train_ds = TrackBSourcePairs(
        manifest=Path("data/manifest.csv"),
        sources=Path("data/sources.json"),
        image_root=Path("/source/CelebAMask-HQ/CelebA-HQ-img"),
        split="train",
        base_seed=202611,
        epoch=0,
    )
    perm = epoch_permutation(len(train_ds), epoch=0, perm_seed_base=2026)
    fixed_indices = perm[:recal_samples]
    recal_subset = Subset(train_ds, fixed_indices)
    recal_loader = DataLoader(recal_subset, batch_size=recal_batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Keep whole model in eval() (protect spectral_norm weight_u/weight_v!), set ONLY BN modules to train()
    model_recal.eval()
    orig_momentums = []
    for m in bn_modules:
        orig_momentums.append(m.momentum)
        m.reset_running_stats()
        m.train()

    tier_counts = {"clean": 0, "mild": 0, "medium": 0, "severe": 0}
    t_recal0 = time.perf_counter()
    with torch.no_grad():
        for batch_idx, batch in enumerate(recal_loader):
            # Exact cumulative moving average: 1 / (batch_idx + 1)
            cma_mom = 1.0 / float(batch_idx + 1)
            for m in bn_modules:
                m.momentum = cma_mom
            lr_batch = batch["lr"].to(device, non_blocking=True)
            _ = model_recal(lr_batch)
            for t in batch["tier"]:
                tier_counts[str(t)] = tier_counts.get(str(t), 0) + 1
    torch.cuda.synchronize()
    recal_seconds = time.perf_counter() - t_recal0

    # Restore eval() and original momentums
    for m, orig_m in zip(bn_modules, orig_momentums):
        m.momentum = orig_m
        m.eval()
    model_recal.eval()

    # Verify bit-exact invariance of ALL weights and ALL non-BN buffers!
    post_state = {k: v.detach().cpu().clone() for k, v in model_recal.state_dict().items()}
    changed_non_bn = []
    changed_bn = []
    bn_max_mean_diff = 0.0
    bn_max_var_diff = 0.0
    for k in pre_state:
        if k in bn_buffer_keys:
            if not torch.isfinite(post_state[k]).all():
                raise FloatingPointError(f"Non-finite BN buffer after recalibration: {k}")
            if not torch.equal(pre_state[k], post_state[k]):
                changed_bn.append(k)
                diff_max = float((post_state[k].float() - pre_state[k].float()).abs().max().item())
                if k.endswith("running_mean"):
                    bn_max_mean_diff = max(bn_max_mean_diff, diff_max)
                elif k.endswith("running_var"):
                    bn_max_var_diff = max(bn_max_var_diff, diff_max)
        else:
            if not torch.equal(pre_state[k], post_state[k]):
                changed_non_bn.append(k)

    if changed_non_bn:
        raise AssertionError(f"Non-BN weights/buffers mutated during BN recalibration: {changed_non_bn[:10]}")

    # Save recalibrated copy checkpoint (original 25k untouched!)
    recal_ckpt_payload = dict(ckpt_25k)
    recal_ckpt_payload["model_state"] = post_state
    recal_ckpt_payload["bn_recalibration"] = {
        "source_checkpoint": HIFACE_TRACK_B_25K,
        "source_checkpoint_sha256": sha_25k,
        "split": "train",
        "num_samples": recal_samples,
        "batch_size": recal_batch_size,
        "base_seed": 202611,
        "perm_seed_base": 2026,
        "epoch": 0,
        "averaging": "cumulative_moving_average (1 / (batch_idx + 1))",
        "tier_counts": tier_counts,
        "bn_layers_updated": len(bn_modules),
        "bn_buffers_changed": len(changed_bn),
        "non_bn_weights_or_buffers_changed": len(changed_non_bn),
        "bn_max_running_mean_abs_diff": round(bn_max_mean_diff, 6),
        "bn_max_running_var_abs_diff": round(bn_max_var_diff, 6),
        "recal_seconds": round(recal_seconds, 2),
    }
    recal_ckpt_path = out_dir / "hifacegan_25k_bn_recal.pt"
    torch.save(recal_ckpt_payload, recal_ckpt_path)
    recal_ckpt_sha = sha256_file(recal_ckpt_path)

    # 4. Evaluate BN-recalibrated 25k on all 3 val256 tiers
    print("[4/4] Evaluating HiFaceGAN Track B 25k (BN-Recalibrated) on val256...", flush=True)
    h25_recal_res, h25_recal_vis = eval_on_val256(model_recal, "hifacegan_25k_bn_recal")

    # Build Grid #2 (full 5-column comparison): Bicubic | Track A 10k | Track B 25k (Orig) | Track B 25k (BN-Recal) | HR
    rows_after = []
    vis_per_image_summary = []
    for sid in vis_ids:
        for tier_name in VAL_TIERS:
            b = bic_vis[(tier_name, sid)]
            a = h10_vis[(tier_name, sid)]
            o = h25_orig_vis[(tier_name, sid)]
            r = h25_recal_vis[(tier_name, sid)]
            rows_after.append({
                "id": sid,
                "tier": tier_name,
                "images": {
                    "bicubic": b["pred_pil"],
                    "h10k": a["pred_pil"],
                    "h25k_orig": o["pred_pil"],
                    "h25k_recal": r["pred_pil"],
                    "hr": o["hr_pil"],
                },
                "captions": {
                    "bicubic": f"PSNR {b['psnr']:.2f} | LPIPS {b['lpips']:.3f} | dY_dark {b['dark']['dark_lt02_dy']:+.3f}",
                    "h10k": f"PSNR {a['psnr']:.2f} | LPIPS {a['lpips']:.3f} | dY_dark {a['dark']['dark_lt02_dy']:+.3f}",
                    "h25k_orig": f"PSNR {o['psnr']:.2f} | LPIPS {o['lpips']:.3f} | dY_dark {o['dark']['dark_lt02_dy']:+.3f}",
                    "h25k_recal": f"PSNR {r['psnr']:.2f} | LPIPS {r['lpips']:.3f} | dY_dark {r['dark']['dark_lt02_dy']:+.3f}",
                    "hr": f"HR (dark<0.2 Y={o['dark']['dark_lt02_hr_mean']:.3f})",
                },
            })
            vis_per_image_summary.append({
                "id": sid,
                "tier": tier_name,
                "bicubic": {"psnr": b["psnr"], "ssim": b["ssim"], "lpips": b["lpips"], "dark_lt02_dy": b["dark"]["dark_lt02_dy"], "global_dy": b["dark"]["global_dy"]},
                "h10k": {"psnr": a["psnr"], "ssim": a["ssim"], "lpips": a["lpips"], "dark_lt02_dy": a["dark"]["dark_lt02_dy"], "global_dy": a["dark"]["global_dy"]},
                "h25k_orig": {"psnr": o["psnr"], "ssim": o["ssim"], "lpips": o["lpips"], "dark_lt02_dy": o["dark"]["dark_lt02_dy"], "global_dy": o["dark"]["global_dy"]},
                "h25k_recal": {"psnr": r["psnr"], "ssim": r["ssim"], "lpips": r["lpips"], "dark_lt02_dy": r["dark"]["dark_lt02_dy"], "global_dy": r["dark"]["global_dy"]},
            })

    save_comparison_grid(
        rows_after,
        [
            ("bicubic", "Bicubic"),
            ("h10k", "HiFaceGAN Track A 10k"),
            ("h25k_orig", "HiFaceGAN Track B 25k (Orig)"),
            ("h25k_recal", "HiFaceGAN 25k (BN-Recal)"),
            ("hr", "HR Ground Truth"),
        ],
        out_dir / "grid_b2_ids_with_bn_recal.png",
    )

    # Confirm original official 25k checkpoint SHA-256 is 100% untouched
    sha_25k_after = sha256_file(Path(HIFACE_TRACK_B_25K))
    if sha_25k_after != HIFACE_TRACK_B_25K_SHA:
        raise AssertionError("Official Track B 25k checkpoint was unexpectedly modified!")

    report = {
        "phase": "HiFaceGAN_BN_Diagnostic_and_Recalibration",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "guardrails": {
            "test_touched": False,
            "official_b3_25k_sha256_unchanged": True,
            "official_b4_untouched": True,
            "recalibration_split": "train",
            "evaluation_split": "val256",
            "non_bn_weights_and_buffers_bit_exact_unchanged": True,
        },
        "vis_ids": vis_ids,
        "bn_recalibration": recal_ckpt_payload["bn_recalibration"],
        "recal_checkpoint_path": str(recal_ckpt_path),
        "recal_checkpoint_sha256": recal_ckpt_sha,
        "val256_results": {
            "bicubic": bic_res,
            "hifacegan_track_a_10k": h10_res,
            "hifacegan_track_b_25k_orig": h25_orig_res,
            "hifacegan_track_b_25k_bn_recal": h25_recal_res,
        },
        "vis_per_image_summary": vis_per_image_summary,
        "grids": {
            "before_bn_recal": str(out_dir / "grid_b2_ids_before_bn_recal.png"),
            "with_bn_recal": str(out_dir / "grid_b2_ids_with_bn_recal.png"),
        },
    }
    (out_dir / "hifacegan_bn_diag_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    runs_volume.commit()
    return report


@app.local_entrypoint()
def main():
    import json
    from pathlib import Path

    report = run_hifacegan_bn_diagnostic.remote(recal_samples=512, recal_batch_size=4)
    local_dir = Path("runs/track_b_hifacegan_bn_diag_v1")
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "hifacegan_bn_diag_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["val256_results"], indent=2))
