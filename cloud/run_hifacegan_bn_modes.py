"""Compare two BatchNorm inference modes on the locked HiFaceGAN Track B 25k checkpoint.

Modes compared on validation (val256_{mild,medium,severe}, 256 images/tier):
- Mode A (Saved BN / B4): standard model.eval(), using the saved running_mean/running_var.
- Mode B (Per-Image BN bs=1): ONLY the 18 BatchNorm layers compute per-image spatial
  mean/variance at batch_size=1 without mutating saved running stats, while ALL other
  layers stay in eval() and ALL weights + buffers remain bit-exact unchanged.

Strict guardrails:
- Does NOT touch test_* or modify any official B3 checkpoints or B4 test results.
- Evaluates strictly on frozen val256_{mild,medium,severe} under exact B2 FP32 protocol.
- Outputs visual grid on the exact 2 B2 validation IDs (celebamask_hq:4246, 15585).
"""

from __future__ import annotations

import modal

CODE_ARCHIVE = "artifacts/face_sr_code.zip"
OUTPUT_RUN = "deep_learning_face_sr/track_b_hifacegan_bn_modes_v1"

B1_BENCHMARKS_ROOT = "/runs/deep_learning_face_sr/track_b_b1_v1/benchmarks"
B2_VIS_IDS_JSON = "/runs/deep_learning_face_sr/track_b_b2_v1/visuals/selected_val_ids.json"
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

app = modal.App("deep-face-sr-hifacegan-bn-modes")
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
    volumes={"/runs": runs_volume},
)
def run_hifacegan_bn_modes_comparison() -> dict:
    import contextlib
    import copy
    import hashlib
    import json
    import statistics
    import time
    from pathlib import Path

    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image, ImageDraw, ImageFont
    from torch.utils.data import DataLoader

    runs_volume.reload()
    _extract_code()

    from face_sr.evaluation import evaluate_sample, rgb_image
    from face_sr.hifacegan import make_hifacegan, per_image_batchnorm
    from face_sr.metrics import dark_brightness_metrics, make_lpips_metric
    from face_sr.pairs import FacePairs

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
        label_h = 46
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

    # 1. Verify locked source checkpoint SHA-256 and metadata
    ckpt_path = Path(HIFACE_TRACK_B_25K)
    sha_before = sha256_file(ckpt_path)
    if sha_before != HIFACE_TRACK_B_25K_SHA:
        raise ValueError(f"Track B 25k SHA mismatch: {sha_before}")

    ckpt_25k = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt_25k.get("architecture") != "hifacegan":
        raise ValueError(f"Unexpected architecture: {ckpt_25k.get('architecture')}")
    if int(ckpt_25k.get("adaptation_step", -1)) != 25_000:
        raise ValueError(f"Unexpected adaptation_step: {ckpt_25k.get('adaptation_step')}")

    vis_ids_payload = json.loads(Path(B2_VIS_IDS_JSON).read_text(encoding="utf-8"))
    vis_ids = list(vis_ids_payload["ids"])
    print(f"Using exact B2 validation IDs: {vis_ids}", flush=True)

    upstream = None
    lpips_metric = make_lpips_metric(net="alex", version="0.1", device=device)

    model = make_hifacegan(upstream, **ckpt_25k["identity"]["model_args"])
    model.load_state_dict(ckpt_25k["model_state"])
    model.to(device).eval()

    bn_modules = [
        (name, m)
        for name, m in model.named_modules()
        if isinstance(m, nn.modules.batchnorm._BatchNorm)
    ]
    non_bn_modules = [
        (name, m)
        for name, m in model.named_modules()
        if not isinstance(m, nn.modules.batchnorm._BatchNorm)
    ]
    if len(bn_modules) != 18:
        raise AssertionError(f"Expected exactly 18 BatchNorm layers, found {len(bn_modules)}")
    print(f"Verified {len(bn_modules)} BatchNorm layers and {len(non_bn_modules)} non-BN modules.", flush=True)

    # Snapshot full state_dict before running either mode
    pre_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Sanity equivalence check against a clone with only those 18 BN layers in train().
    first_val_ds = FacePairs(Path(B1_BENCHMARKS_ROOT) / "val256_mild", split="val")
    sample_lr = first_val_ds[0]["lr"][None].to(device)
    with per_image_batchnorm(model), torch.inference_mode():
        out_ctx = model(sample_lr)

    model_clone = make_hifacegan(upstream, **ckpt_25k["identity"]["model_args"])
    model_clone.load_state_dict(copy.deepcopy(ckpt_25k["model_state"]))
    model_clone.to(device).eval()
    for _, m in model_clone.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.train()
    with torch.no_grad():
        out_train_bn = model_clone(sample_lr)
    equiv_max_abs_diff = float((out_ctx - out_train_bn).abs().max().item())
    del model_clone, out_ctx, out_train_bn, sample_lr
    torch.cuda.empty_cache()
    print(f"Per-image BN equivalence check max_abs_diff = {equiv_max_abs_diff:.3e}", flush=True)
    if equiv_max_abs_diff >= 1e-6:
        raise AssertionError(f"Per-image BN context differs from train()-mode BN: {equiv_max_abs_diff}")

    # Assert pre_state was not mutated during equivalence check either
    for k, v in model.state_dict().items():
        if not torch.equal(pre_state[k], v.detach().cpu()):
            raise AssertionError(f"State mutated during equivalence check at key {k}")

    VAL_TIERS = ("val256_mild", "val256_medium", "val256_severe")

    def assert_all_non_bn_eval() -> bool:
        for name, m in non_bn_modules:
            if m.training:
                raise AssertionError(f"Non-BN module '{name}' is NOT in eval() mode!")
        return True

    def eval_on_val256(eval_model: nn.Module | None, tag: str, use_per_image_bn: bool = False) -> tuple[dict, dict]:
        per_tier = {}
        vis_captures = {}
        ctx = per_image_batchnorm(eval_model) if use_per_image_bn else contextlib.nullcontext()
        with ctx:
            if eval_model is not None:
                assert_all_non_bn_eval()
            for tier_name in VAL_TIERS:
                ds = FacePairs(Path(B1_BENCHMARKS_ROOT) / tier_name, split="val")
                if len(ds) != 256:
                    raise AssertionError(f"Expected 256 val images in {tier_name}, got {len(ds)}")
                loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
                psnrs, ssims, lpipss = [], [], []
                g_dys, g_abs, d02_dys, d02_abs, dp20_dys, dp20_abs, d02_preds, d02_hrs = (
                    [], [], [], [], [], [], [], []
                )
                with torch.inference_mode():
                    for sample in loader:
                        sid = str(sample["id"][0])
                        scored = evaluate_sample(
                            sample["lr"][0], sample["hr"][0], model=eval_model, device=device,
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
                        g_abs.append(dm["global_abs_dy"])
                        if not np.isnan(dm["dark_lt02_dy"]):
                            d02_dys.append(dm["dark_lt02_dy"])
                            d02_abs.append(dm["dark_lt02_abs_dy"])
                            d02_preds.append(dm["dark_lt02_pred_mean"])
                            d02_hrs.append(dm["dark_lt02_hr_mean"])
                        dp20_dys.append(dm["dark_p20_dy"])
                        dp20_abs.append(dm["dark_p20_abs_dy"])

                        if sid in vis_ids:
                            vis_captures[(tier_name, sid)] = {
                                "pred_pil": rgb_image(scored.prediction),
                                "hr_pil": rgb_image(scored.target),
                                "psnr": p_val,
                                "ssim": s_val,
                                "lpips": l_val,
                                "dark": dm,
                            }

                if eval_model is not None:
                    assert_all_non_bn_eval()

                per_tier[tier_name] = {
                    "count": len(psnrs),
                    "psnr_rgb_mean": float(statistics.fmean(psnrs)),
                    "ssim_rgb_mean": float(statistics.fmean(ssims)),
                    "lpips_mean": float(statistics.fmean(lpipss)),
                    "global_dy_mean": float(statistics.fmean(g_dys)),
                    "global_dy_255_mean": float(statistics.fmean(g_dys)) * 255.0,
                    "global_abs_dy_mean": float(statistics.fmean(g_abs)),
                    "global_abs_dy_255_mean": float(statistics.fmean(g_abs)) * 255.0,
                    "dark_lt02_dy_mean": float(statistics.fmean(d02_dys)),
                    "dark_lt02_dy_255_mean": float(statistics.fmean(d02_dys)) * 255.0,
                    "dark_lt02_abs_dy_mean": float(statistics.fmean(d02_abs)),
                    "dark_lt02_abs_dy_255_mean": float(statistics.fmean(d02_abs)) * 255.0,
                    "dark_lt02_pred_mean": float(statistics.fmean(d02_preds)),
                    "dark_lt02_hr_mean": float(statistics.fmean(d02_hrs)),
                    "dark_p20_dy_mean": float(statistics.fmean(dp20_dys)),
                    "dark_p20_dy_255_mean": float(statistics.fmean(dp20_dys)) * 255.0,
                    "dark_p20_abs_dy_mean": float(statistics.fmean(dp20_abs)),
                    "dark_p20_abs_dy_255_mean": float(statistics.fmean(dp20_abs)) * 255.0,
                }
                t_info = per_tier[tier_name]
                print(
                    f"[{tag} | {tier_name}] PSNR={t_info['psnr_rgb_mean']:.4f}, "
                    f"SSIM={t_info['ssim_rgb_mean']:.4f}, LPIPS={t_info['lpips_mean']:.4f}, "
                    f"dark<0.2 signed={t_info['dark_lt02_dy_mean']:+.4f} ({t_info['dark_lt02_dy_255_mean']:+.1f}/255), "
                    f"abs={t_info['dark_lt02_abs_dy_mean']:.4f} ({t_info['dark_lt02_abs_dy_255_mean']:.1f}/255)",
                    flush=True,
                )

        macro_keys = (
            "psnr_rgb_mean",
            "ssim_rgb_mean",
            "lpips_mean",
            "global_dy_mean",
            "global_dy_255_mean",
            "global_abs_dy_mean",
            "global_abs_dy_255_mean",
            "dark_lt02_dy_mean",
            "dark_lt02_dy_255_mean",
            "dark_lt02_abs_dy_mean",
            "dark_lt02_abs_dy_255_mean",
            "dark_p20_dy_mean",
            "dark_p20_dy_255_mean",
            "dark_p20_abs_dy_mean",
            "dark_p20_abs_dy_255_mean",
        )
        macro = {k: float(statistics.fmean(per_tier[t][k] for t in VAL_TIERS)) for k in macro_keys}
        return {"per_tier": per_tier, "macro_mean": macro}, vis_captures

    print("[1/3] Evaluating Bicubic on val256...", flush=True)
    bic_res, bic_vis = eval_on_val256(None, "bicubic", use_per_image_bn=False)

    print("[2/3] Evaluating HiFaceGAN 25k Mode A (Saved BN stats / B4) on val256...", flush=True)
    mode_a_res, mode_a_vis = eval_on_val256(model, "saved_bn", use_per_image_bn=False)

    post_a_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    mode_a_changed_keys = [k for k in pre_state if not torch.equal(pre_state[k], post_a_state[k])]
    if mode_a_changed_keys:
        raise AssertionError(f"State mutated after Mode A: {mode_a_changed_keys}")

    print("[3/3] Evaluating HiFaceGAN 25k Mode B (Per-Image BN bs=1, non-BN eval) on val256...", flush=True)
    mode_b_res, mode_b_vis = eval_on_val256(model, "per_image_bn_bs1", use_per_image_bn=True)

    post_b_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    mode_b_changed_keys = [k for k in pre_state if not torch.equal(pre_state[k], post_b_state[k])]
    if mode_b_changed_keys:
        raise AssertionError(f"Weights or buffers mutated after Mode B: {mode_b_changed_keys}")

    # Confirm source checkpoint file SHA-256 untouched
    sha_after = sha256_file(ckpt_path)
    if sha_after != HIFACE_TRACK_B_25K_SHA:
        raise AssertionError(f"Locked 25k checkpoint SHA changed: {sha_after}")

    # Compute exact deltas (Mode B - Mode A) per tier and macro
    delta_metrics = (
        "psnr_rgb_mean",
        "ssim_rgb_mean",
        "lpips_mean",
        "global_dy_mean",
        "global_abs_dy_mean",
        "dark_lt02_dy_mean",
        "dark_lt02_dy_255_mean",
        "dark_lt02_abs_dy_mean",
        "dark_lt02_abs_dy_255_mean",
        "dark_p20_dy_mean",
        "dark_p20_dy_255_mean",
        "dark_p20_abs_dy_mean",
        "dark_p20_abs_dy_255_mean",
    )
    deltas = {
        "per_tier": {
            t: {
                k: mode_b_res["per_tier"][t][k] - mode_a_res["per_tier"][t][k]
                for k in delta_metrics
            }
            for t in VAL_TIERS
        },
        "macro_mean": {
            k: mode_b_res["macro_mean"][k] - mode_a_res["macro_mean"][k]
            for k in delta_metrics
        },
    }

    # Build 4-column visual comparison grid on the exact 2 B2 IDs
    grid_rows = []
    vis_per_image_summary = []
    for sid in vis_ids:
        for tier_name in VAL_TIERS:
            b = bic_vis[(tier_name, sid)]
            a = mode_a_vis[(tier_name, sid)]
            c = mode_b_vis[(tier_name, sid)]
            grid_rows.append({
                "id": sid,
                "tier": tier_name,
                "images": {
                    "bicubic": b["pred_pil"],
                    "saved_bn": a["pred_pil"],
                    "per_img_bn": c["pred_pil"],
                    "hr": a["hr_pil"],
                },
                "captions": {
                    "bicubic": (
                        f"PSNR {b['psnr']:.2f} | SSIM {b['ssim']:.3f} | LPIPS {b['lpips']:.3f}\n"
                        f"dY_dark {b['dark']['dark_lt02_dy']:+.3f} | |dY|_dark {b['dark']['dark_lt02_abs_dy']:.3f}"
                    ),
                    "saved_bn": (
                        f"PSNR {a['psnr']:.2f} | SSIM {a['ssim']:.3f} | LPIPS {a['lpips']:.3f}\n"
                        f"dY_dark {a['dark']['dark_lt02_dy']:+.3f} | |dY|_dark {a['dark']['dark_lt02_abs_dy']:.3f}"
                    ),
                    "per_img_bn": (
                        f"PSNR {c['psnr']:.2f} | SSIM {c['ssim']:.3f} | LPIPS {c['lpips']:.3f}\n"
                        f"dY_dark {c['dark']['dark_lt02_dy']:+.3f} | |dY|_dark {c['dark']['dark_lt02_abs_dy']:.3f}"
                    ),
                    "hr": f"HR Ground Truth\ndark<0.2 mean Y={a['dark']['dark_lt02_hr_mean']:.3f}",
                },
            })
            vis_per_image_summary.append({
                "id": sid,
                "tier": tier_name,
                "bicubic": {
                    "psnr": b["psnr"],
                    "ssim": b["ssim"],
                    "lpips": b["lpips"],
                    "dark_lt02_dy": b["dark"]["dark_lt02_dy"],
                    "dark_lt02_abs_dy": b["dark"]["dark_lt02_abs_dy"],
                    "dark_p20_dy": b["dark"]["dark_p20_dy"],
                    "dark_p20_abs_dy": b["dark"]["dark_p20_abs_dy"],
                    "global_dy": b["dark"]["global_dy"],
                },
                "saved_bn": {
                    "psnr": a["psnr"],
                    "ssim": a["ssim"],
                    "lpips": a["lpips"],
                    "dark_lt02_dy": a["dark"]["dark_lt02_dy"],
                    "dark_lt02_abs_dy": a["dark"]["dark_lt02_abs_dy"],
                    "dark_p20_dy": a["dark"]["dark_p20_dy"],
                    "dark_p20_abs_dy": a["dark"]["dark_p20_abs_dy"],
                    "global_dy": a["dark"]["global_dy"],
                },
                "per_image_bn_bs1": {
                    "psnr": c["psnr"],
                    "ssim": c["ssim"],
                    "lpips": c["lpips"],
                    "dark_lt02_dy": c["dark"]["dark_lt02_dy"],
                    "dark_lt02_abs_dy": c["dark"]["dark_lt02_abs_dy"],
                    "dark_p20_dy": c["dark"]["dark_p20_dy"],
                    "dark_p20_abs_dy": c["dark"]["dark_p20_abs_dy"],
                    "global_dy": c["dark"]["global_dy"],
                },
            })

    grid_path = out_dir / "grid_b2_ids_bn_modes.png"
    save_comparison_grid(
        grid_rows,
        [
            ("bicubic", "Bicubic"),
            ("saved_bn", "HiFaceGAN 25k (Saved BN / B4)"),
            ("per_img_bn", "HiFaceGAN 25k (Per-Image BN bs=1)"),
            ("hr", "HR Ground Truth"),
        ],
        grid_path,
    )

    report = {
        "phase": "HiFaceGAN_25k_BN_Mode_Comparison_Validation_Only",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": {
            "path": HIFACE_TRACK_B_25K,
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "architecture": ckpt_25k.get("architecture"),
            "adaptation_step": ckpt_25k.get("adaptation_step"),
        },
        "verification": {
            "bn_layer_count": len(bn_modules),
            "non_bn_module_count": len(non_bn_modules),
            "all_non_bn_eval_mode_verified": True,
            "total_state_dict_keys": len(pre_state),
            "changed_keys_after_mode_a": len(mode_a_changed_keys),
            "changed_keys_after_mode_b": len(mode_b_changed_keys),
            "state_dict_bit_exact_unchanged": (
                len(mode_a_changed_keys) == 0 and len(mode_b_changed_keys) == 0
            ),
            "per_image_bn_vs_train_bn_max_abs_diff": equiv_max_abs_diff,
            "official_b3_25k_sha256_unchanged": sha_after == HIFACE_TRACK_B_25K_SHA,
            "official_b4_untouched": True,
            "test_touched": False,
        },
        "vis_ids": vis_ids,
        "grid_path": str(grid_path),
        "grid_sha256": sha256_file(grid_path),
        "val256_results": {
            "bicubic": bic_res,
            "hifacegan_25k_saved_bn": mode_a_res,
            "hifacegan_25k_per_image_bn_bs1": mode_b_res,
        },
        "delta_per_image_bn_minus_saved_bn": deltas,
        "vis_per_image_summary": vis_per_image_summary,
    }
    report_path = out_dir / "hifacegan_bn_modes_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    runs_volume.commit()
    return report


@app.local_entrypoint()
def main():
    import json
    from pathlib import Path

    report = run_hifacegan_bn_modes_comparison.remote()
    local_dir = Path("runs/track_b_hifacegan_bn_modes_v1")
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "hifacegan_bn_modes_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["verification"], indent=2))
    print(json.dumps(report["val256_results"], indent=2))
    print(json.dumps(report["delta_per_image_bn_minus_saved_bn"], indent=2))
