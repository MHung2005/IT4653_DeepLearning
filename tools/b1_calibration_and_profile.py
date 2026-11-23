"""Track B Phase B1: 8-sample sequential Calibration Gate and <=50-step probe profiler."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset

from face_sr.degradation import check_pinned_environment, runtime_versions
from face_sr.hifacegan import UPSTREAM_COMMIT as HIFACEGAN_COMMIT, make_hifacegan
from face_sr.pairs import FacePairs
from face_sr.perceptual_loss import VGG19_LAYER_INDICES, VGG19PerceptualLoss
from face_sr.psfrgan import (
    UPSTREAM_COMMIT as PSFRGAN_COMMIT,
    PSFRGANX4,
    make_psfr_generator,
    make_psfr_parse,
)
from face_sr.sparnet import UPSTREAM_COMMIT as SPARNET_COMMIT, make_sparnet
from face_sr.track_b_pairs import EpochTrackBDataset, TrackBSourcePairs, epoch_permutation


C_MIN = 0.25
C_MAX = 0.50
TARGET_RATIO_REFERENCE = 0.35
CALIBRATION_SEED = 2026
T_MAX_COSINE = 25_000
MAX_PROBE_STEPS_B1 = 50
WARMUP_STEPS_STEADY = 3
MAX_CONSECUTIVE_AMP_SKIPS = 2
HIFACE_T4_VRAM_LIMIT_GB = 14.5

EXPECTED_CALIBRATED_LAMBDA_035: dict[str, float] = {
    "sparnet": 0.5232924601132359,
    "hifacegan": 0.38304681871216395,
    "psfrgan": 0.14064130695056742,
}

ARCH_DEFAULTS: dict[str, dict[str, Any]] = {
    "sparnet": {
        "lr": 1e-4,
        "upstream": None,
        "expected_model": "SPARNet-x4-L1",
        "expected_step": 25_000,
    },
    "hifacegan": {
        "lr": 5e-5,
        "upstream": None,
        "expected_model": "HiFaceGAN-x4-L1",
        "expected_step": 10_000,
    },
    "psfrgan": {
        "lr": 1e-4,
        "upstream": None,
        "expected_model": "PSFRGAN-x4-L1",
        "expected_step": 10_000,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HiFaceExpMonitor:
    """Instrument every exp() call in HiFaceGAN generator.lip2d (and verify vendored exp() sites)."""

    def __init__(self) -> None:
        self.reset()
        self._inside_lip2d = False
        self._other_exp_calls = 0

    def reset(self) -> None:
        self.lip2d_calls = 0
        self.input_dtypes: set[str] = set()
        self.output_dtypes: set[str] = set()
        self.logit_min: float | None = None
        self.logit_max: float | None = None
        self.logit_nonfinite: int = 0
        self.exp_total_elems: int = 0
        self.exp_nonfinite_elems: int = 0
        self.exp_max_finite: float | None = None
        self.denom_min: float | None = None
        self.denom_zero_elems: int = 0
        self.denom_nonfinite_elems: int = 0
        self.output_nonfinite_elems: int = 0
        self._other_exp_calls = 0

    @contextmanager
    def attach(self, enabled: bool):
        if not enabled:
            yield self
            return

        gen_mod = sys.modules.get("models.networks.generator")
        if gen_mod is None or not hasattr(gen_mod, "lip2d"):
            raise RuntimeError("HiFaceGAN generator module (models.networks.generator.lip2d) not loaded")

        orig_lip2d = gen_mod.lip2d
        orig_tensor_exp = torch.Tensor.exp
        orig_torch_exp = torch.exp
        monitor = self

        def wrapped_lip2d(x, logit, kernel=3, stride=2, padding=1):
            monitor.lip2d_calls += 1
            monitor.input_dtypes.add(str(logit.dtype).replace("torch.", ""))
            l_det = logit.detach()
            l_finite = torch.isfinite(l_det)
            monitor.logit_nonfinite += int((~l_finite).sum().item())
            if l_finite.any():
                l_vals = l_det[l_finite]
                cur_min = float(l_vals.min().item())
                cur_max = float(l_vals.max().item())
                monitor.logit_min = cur_min if monitor.logit_min is None else min(monitor.logit_min, cur_min)
                monitor.logit_max = cur_max if monitor.logit_max is None else max(monitor.logit_max, cur_max)

            monitor._inside_lip2d = True
            try:
                weight = orig_tensor_exp(logit)
            finally:
                monitor._inside_lip2d = False

            monitor.output_dtypes.add(str(weight.dtype).replace("torch.", ""))
            w_det = weight.detach()
            w_finite = torch.isfinite(w_det)
            monitor.exp_total_elems += int(w_det.numel())
            monitor.exp_nonfinite_elems += int((~w_finite).sum().item())
            if w_finite.any():
                w_max = float(w_det[w_finite].max().item())
                monitor.exp_max_finite = w_max if monitor.exp_max_finite is None else max(monitor.exp_max_finite, w_max)

            num = F.avg_pool2d(x * weight, kernel, stride, padding)
            denom = F.avg_pool2d(weight, kernel, stride, padding)
            d_det = denom.detach()
            d_finite = torch.isfinite(d_det)
            monitor.denom_nonfinite_elems += int((~d_finite).sum().item())
            monitor.denom_zero_elems += int((d_det == 0).sum().item())
            if d_finite.any():
                d_min = float(d_det[d_finite].min().item())
                monitor.denom_min = d_min if monitor.denom_min is None else min(monitor.denom_min, d_min)

            out = num / denom
            out_det = out.detach()
            monitor.output_nonfinite_elems += int((~torch.isfinite(out_det)).sum().item())
            return out

        def wrapped_tensor_exp(tensor_self, *args, **kwargs):
            if not monitor._inside_lip2d:
                monitor._other_exp_calls += 1
            return orig_tensor_exp(tensor_self, *args, **kwargs)

        def wrapped_torch_exp(tensor_in, *args, **kwargs):
            if not monitor._inside_lip2d:
                monitor._other_exp_calls += 1
            return orig_torch_exp(tensor_in, *args, **kwargs)

        gen_mod.lip2d = wrapped_lip2d
        torch.Tensor.exp = wrapped_tensor_exp
        torch.exp = wrapped_torch_exp
        try:
            yield monitor
        finally:
            gen_mod.lip2d = orig_lip2d
            torch.Tensor.exp = orig_tensor_exp
            torch.exp = orig_torch_exp

    def summary(self) -> dict[str, Any]:
        ratio = (
            self.exp_nonfinite_elems / self.exp_total_elems
            if self.exp_total_elems > 0
            else 0.0
        )
        return {
            "lip2d_calls": self.lip2d_calls,
            "other_exp_calls": self._other_exp_calls,
            "input_dtypes": sorted(self.input_dtypes),
            "output_dtypes": sorted(self.output_dtypes),
            "logit_min": self.logit_min,
            "logit_max": self.logit_max,
            "logit_nonfinite_elems": self.logit_nonfinite,
            "exp_total_elems": self.exp_total_elems,
            "exp_nonfinite_elems": self.exp_nonfinite_elems,
            "exp_nonfinite_ratio": ratio,
            "exp_max_finite": self.exp_max_finite,
            "denom_min": self.denom_min,
            "denom_zero_elems": self.denom_zero_elems,
            "denom_nonfinite_elems": self.denom_nonfinite_elems,
            "output_nonfinite_elems": self.output_nonfinite_elems,
            "overflow_confirmed": bool(self.exp_nonfinite_elems > 0),
        }


def load_track_a_model(
    architecture: str,
    checkpoint_path: Path,
    fpn_checkpoint: Path | None,
    upstream: Path | None,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    spec = ARCH_DEFAULTS[architecture]
    resolved_upstream = upstream
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ident = ckpt.get("identity", {})
    if ident.get("model") != spec["expected_model"] or ckpt.get("step") != spec["expected_step"]:
        raise ValueError(
            f"Unexpected Track A checkpoint for {architecture}: "
            f"model={ident.get('model')}, step={ckpt.get('step')}"
        )

    model_args = ident["model_args"]
    meta: dict[str, Any] = {
        "architecture": architecture,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "init_step": ckpt["step"],
        "model_args": model_args,
    }
    if architecture == "sparnet":
        model = make_sparnet(resolved_upstream, **model_args)
        meta["upstream_commit"] = SPARNET_COMMIT
    elif architecture == "hifacegan":
        model = make_hifacegan(resolved_upstream, **model_args)
        meta["upstream_commit"] = HIFACEGAN_COMMIT
    elif architecture == "psfrgan":
        if fpn_checkpoint is None:
            raise ValueError("--fpn-checkpoint is required for psfrgan")
        fpn_ckpt = torch.load(fpn_checkpoint, map_location="cpu", weights_only=False)
        fpn_ident = fpn_ckpt.get("identity", {})
        if fpn_ident.get("model") != "PSFR-FPN-x4" or fpn_ckpt.get("step") != 10_000:
            raise ValueError(
                f"Expected PSFR-FPN-x4 step 10000, got {fpn_ident.get('model')} step {fpn_ckpt.get('step')}"
            )
        fpn_sha = sha256_file(fpn_checkpoint)
        if ident.get("fpn", {}).get("checkpoint_sha256") != fpn_sha:
            raise ValueError("PSFRGAN checkpoint FPN hash does not match provided FPN checkpoint")
        parse_net = make_psfr_parse(resolved_upstream)
        parse_net.load_state_dict(fpn_ckpt["model_state"])
        generator = make_psfr_generator(resolved_upstream, **model_args)
        model = PSFRGANX4(parse_net, generator)
        meta["upstream_commit"] = PSFRGAN_COMMIT
        meta["fpn_checkpoint"] = str(fpn_checkpoint)
        meta["fpn_sha256"] = fpn_sha
        meta["fpn_step"] = fpn_ckpt["step"]
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    model.load_state_dict(ckpt["model_state"])
    model.to(device).train()
    if architecture == "psfrgan":
        assert not model.parse_net.training
        assert all(not p.requires_grad for p in model.parse_net.parameters())
    return model, meta


def _grad_l2_norm(parameters: list[nn.Parameter]) -> tuple[float, bool]:
    sq_sum = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            return float("nan"), True
        sq_sum += float(g.float().pow(2).sum().item())
    return math.sqrt(sq_sum), False


def _update_tensor_digest(digest: "hashlib._Hash", name: str, tensor: torch.Tensor) -> None:
    t = tensor.detach().cpu().contiguous()
    digest.update(f"{name}:{t.dtype}:{tuple(t.shape)}:".encode("utf-8"))
    if t.numel() > 0:
        digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())


def compute_model_state_hashes(model: nn.Module) -> dict[str, Any]:
    """Hash all parameters, mutable buffers, and module training flags bit-exactly."""
    param_digest = hashlib.sha256()
    buf_digest = hashlib.sha256()
    mode_digest = hashlib.sha256()

    num_params = 0
    for name, param in model.named_parameters():
        _update_tensor_digest(param_digest, name, param)
        num_params += 1

    num_buffers = 0
    for name, buf in model.named_buffers():
        _update_tensor_digest(buf_digest, name, buf)
        num_buffers += 1

    for name, mod in model.named_modules():
        mode_digest.update(f"{name}:{int(mod.training)};".encode("utf-8"))

    params_sha = param_digest.hexdigest()
    buffers_sha = buf_digest.hexdigest()
    mode_sha = mode_digest.hexdigest()
    full_sha = hashlib.sha256(
        f"{params_sha}:{buffers_sha}:{mode_sha}".encode("utf-8")
    ).hexdigest()
    return {
        "parameters_sha256": params_sha,
        "buffers_sha256": buffers_sha,
        "mode_sha256": mode_sha,
        "full_state_sha256": full_sha,
        "num_parameters": num_params,
        "num_buffers": num_buffers,
        "training_flag": bool(model.training),
    }


def _seed_calibration(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _sample_id(sample: dict[str, Any], fallback_idx: int) -> str:
    raw_id = sample.get("id")
    if raw_id is None or raw_id == "":
        raw_id = sample.get("image_id")
    if raw_id is None or raw_id == "":
        return f"idx_{fallback_idx}"
    return str(raw_id)


def _run_single_calibration_pass(
    pass_name: str,
    model_loader: Any,
    cal_pairs: Any,
    device: torch.device,
    lr: float,
    seed: int,
    vgg_loss: VGG19PerceptualLoss | None,
    monitor_hiface: bool,
    return_grads: bool,
) -> dict[str, Any]:
    if pass_name not in ("l1", "pcp"):
        raise ValueError(f"Unsupported calibration pass: {pass_name}")
    if pass_name == "pcp" and vgg_loss is None:
        raise ValueError("vgg_loss is required for the pcp calibration pass")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    _seed_calibration(seed, device)
    model, meta = model_loader()
    model.to(device).train()
    if hasattr(model, "parse_net"):
        model.parse_net.eval()

    if vgg_loss is not None:
        model_param_ids = {id(p) for p in model.parameters()}
        if any(id(p) in model_param_ids for p in vgg_loss.parameters()):
            raise AssertionError("VGG parameters leaked into generator model")

    state_hashes_before = compute_model_state_hashes(model)

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable = [p for _, p in named_trainable]
    optimizer = torch.optim.Adam(trainable, lr=lr, betas=(0.9, 0.999))
    optimizer.zero_grad(set_to_none=True)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=1024.0)

    monitor = HiFaceExpMonitor()
    values: list[float] = []
    image_ids: list[str] = []

    _seed_calibration(seed, device)
    with monitor.attach(monitor_hiface):
        n_pairs = len(cal_pairs)
        for idx in range(n_pairs):
            sample = cal_pairs[idx]
            image_ids.append(_sample_id(sample, idx))
            lr_t = sample["lr"][None].to(device, non_blocking=True)
            hr_t = sample["hr"][None].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                sr_t = model(lr_t)
            if not torch.isfinite(sr_t).all():
                raise FloatingPointError(
                    f"Non-finite sr during calibration {pass_name} pass at idx={idx}"
                )
            if pass_name == "l1":
                loss = F.l1_loss(sr_t.float(), hr_t.float())
            else:
                loss = vgg_loss(sr_t, hr_t)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite {pass_name.upper()} loss at idx={idx}"
                )
            values.append(float(loss.item()))
            scaler.scale(loss / n_pairs).backward()

    # Never call scaler.step(optimizer) or optimizer.step() during calibration.
    scaler.unscale_(optimizer)
    grad_norm, nonfinite_grad = _grad_l2_norm(trainable)
    grads_snapshot = (
        {
            name: (p.grad.detach().cpu().clone() if p.grad is not None else None)
            for name, p in named_trainable
        }
        if return_grads
        else None
    )
    state_hashes_after = compute_model_state_hashes(model)
    optimizer.zero_grad(set_to_none=True)

    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )

    exp_summary = monitor.summary() if monitor_hiface else None
    del optimizer, scaler, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "pass": pass_name,
        "meta": meta,
        "image_ids": image_ids,
        "values": values,
        "mean_loss": float(sum(values) / len(values)),
        "grad_norm": grad_norm,
        "nonfinite_grad": nonfinite_grad,
        "state_hashes_before": state_hashes_before,
        "state_hashes_after": state_hashes_after,
        "parameters_unchanged": (
            state_hashes_after["parameters_sha256"]
            == state_hashes_before["parameters_sha256"]
        ),
        "buffers_mutated_during_pass": (
            state_hashes_after["buffers_sha256"] != state_hashes_before["buffers_sha256"]
        ),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "hiface_exp": exp_summary,
        "grads_snapshot": grads_snapshot,
    }


def _merge_hiface_exp(
    l1_exp: dict[str, Any] | None,
    pcp_exp: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if l1_exp is None or pcp_exp is None:
        return l1_exp or pcp_exp

    def _opt_min(a: float | None, b: float | None) -> float | None:
        vals = [x for x in (a, b) if x is not None]
        return min(vals) if vals else None

    def _opt_max(a: float | None, b: float | None) -> float | None:
        vals = [x for x in (a, b) if x is not None]
        return max(vals) if vals else None

    exp_total = l1_exp["exp_total_elems"] + pcp_exp["exp_total_elems"]
    exp_nonfinite = l1_exp["exp_nonfinite_elems"] + pcp_exp["exp_nonfinite_elems"]
    return {
        "lip2d_calls": l1_exp["lip2d_calls"] + pcp_exp["lip2d_calls"],
        "other_exp_calls": l1_exp["other_exp_calls"] + pcp_exp["other_exp_calls"],
        "input_dtypes": sorted(set(l1_exp["input_dtypes"]) | set(pcp_exp["input_dtypes"])),
        "output_dtypes": sorted(set(l1_exp["output_dtypes"]) | set(pcp_exp["output_dtypes"])),
        "logit_min": _opt_min(l1_exp["logit_min"], pcp_exp["logit_min"]),
        "logit_max": _opt_max(l1_exp["logit_max"], pcp_exp["logit_max"]),
        "logit_nonfinite_elems": (
            l1_exp["logit_nonfinite_elems"] + pcp_exp["logit_nonfinite_elems"]
        ),
        "exp_total_elems": exp_total,
        "exp_nonfinite_elems": exp_nonfinite,
        "exp_nonfinite_ratio": (exp_nonfinite / exp_total) if exp_total > 0 else 0.0,
        "exp_max_finite": _opt_max(l1_exp["exp_max_finite"], pcp_exp["exp_max_finite"]),
        "denom_min": _opt_min(l1_exp["denom_min"], pcp_exp["denom_min"]),
        "denom_zero_elems": l1_exp["denom_zero_elems"] + pcp_exp["denom_zero_elems"],
        "denom_nonfinite_elems": (
            l1_exp["denom_nonfinite_elems"] + pcp_exp["denom_nonfinite_elems"]
        ),
        "output_nonfinite_elems": (
            l1_exp["output_nonfinite_elems"] + pcp_exp["output_nonfinite_elems"]
        ),
        "overflow_confirmed": bool(exp_nonfinite > 0),
    }


def calibrate_with_loader(
    model_loader: Any,
    cal_pairs: Any,
    vgg_loss: VGG19PerceptualLoss,
    device: torch.device,
    lr: float,
    *,
    seed: int = CALIBRATION_SEED,
    pass_order: tuple[str, str] = ("l1", "pcp"),
    monitor_hiface: bool = False,
    return_grads: bool = False,
) -> dict[str, Any]:
    """Measure L1 and PCP mean losses & gradients from two independent fresh model loads."""
    if tuple(sorted(pass_order)) != ("l1", "pcp"):
        raise ValueError(f"pass_order must be a permutation of ('l1', 'pcp'), got {pass_order}")
    if len(cal_pairs) == 0:
        raise ValueError("cal_pairs must not be empty")

    results: dict[str, dict[str, Any]] = {}
    for pass_name in pass_order:
        results[pass_name] = _run_single_calibration_pass(
            pass_name=pass_name,
            model_loader=model_loader,
            cal_pairs=cal_pairs,
            device=device,
            lr=lr,
            seed=seed,
            vgg_loss=(vgg_loss if pass_name == "pcp" else None),
            monitor_hiface=monitor_hiface,
            return_grads=return_grads,
        )

    l1_res = results["l1"]
    pcp_res = results["pcp"]

    for hash_key in (
        "parameters_sha256",
        "buffers_sha256",
        "mode_sha256",
        "full_state_sha256",
    ):
        if (
            l1_res["state_hashes_before"][hash_key]
            != pcp_res["state_hashes_before"][hash_key]
        ):
            raise AssertionError(
                f"Initial model state hash mismatch for {hash_key}: "
                f"l1={l1_res['state_hashes_before'][hash_key]} vs "
                f"pcp={pcp_res['state_hashes_before'][hash_key]}"
            )
    if not (l1_res["parameters_unchanged"] and pcp_res["parameters_unchanged"]):
        raise AssertionError("Model parameters mutated during zero-step calibration")
    if l1_res["image_ids"] != pcp_res["image_ids"]:
        raise AssertionError(
            f"Calibration sample order mismatch: {l1_res['image_ids']} != {pcp_res['image_ids']}"
        )

    grad_norm_l1 = l1_res["grad_norm"]
    grad_norm_pcp = pcp_res["grad_norm"]
    nonfinite_g_l1 = l1_res["nonfinite_grad"]
    nonfinite_g_pcp = pcp_res["nonfinite_grad"]

    if nonfinite_g_l1 or nonfinite_g_pcp or grad_norm_pcp <= 0.0:
        lambda_min = None
        lambda_max = None
        lambda_ref_035 = None
        status = "CALIBRATION_NONFINITE_OR_ZERO_GRAD"
    else:
        lambda_min = C_MIN * grad_norm_l1 / grad_norm_pcp
        lambda_max = C_MAX * grad_norm_l1 / grad_norm_pcp
        lambda_ref_035 = TARGET_RATIO_REFERENCE * grad_norm_l1 / grad_norm_pcp
        status = "OK"

    return {
        "status": status,
        "meta": l1_res["meta"],
        "pass_order": list(pass_order),
        "calibration_seed": seed,
        "batch_size": 1,
        "amp_init_scale": 1024.0,
        "optimizer_steps": 0,
        "independent_model_loads": 2,
        "calibration_image_ids": l1_res["image_ids"],
        "state_hash_before_l1": l1_res["state_hashes_before"],
        "state_hash_before_pcp": pcp_res["state_hashes_before"],
        "state_hash_after_l1": l1_res["state_hashes_after"],
        "state_hash_after_pcp": pcp_res["state_hashes_after"],
        "initial_state_bit_exact": True,
        "buffers_mutated_during_l1_forward": l1_res["buffers_mutated_during_pass"],
        "buffers_mutated_during_pcp_forward": pcp_res["buffers_mutated_during_pass"],
        "mean_l1": l1_res["mean_loss"],
        "mean_pcp_raw": pcp_res["mean_loss"],
        "per_image_l1": l1_res["values"],
        "per_image_pcp_raw": pcp_res["values"],
        "grad_norm_l1": grad_norm_l1,
        "grad_norm_pcp": grad_norm_pcp,
        "nonfinite_grad_l1": nonfinite_g_l1,
        "nonfinite_grad_pcp": nonfinite_g_pcp,
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "target_ratio_reference": TARGET_RATIO_REFERENCE,
        "lambda_ref_035": lambda_ref_035,
        "peak_vram_l1_gb": l1_res["peak_vram_gb"],
        "peak_vram_pcp_gb": pcp_res["peak_vram_gb"],
        "peak_vram_gb": round(max(l1_res["peak_vram_gb"], pcp_res["peak_vram_gb"]), 4),
        "hiface_exp_l1": l1_res["hiface_exp"],
        "hiface_exp_pcp": pcp_res["hiface_exp"],
        "hiface_exp_merged": _merge_hiface_exp(l1_res["hiface_exp"], pcp_res["hiface_exp"]),
        "grads_l1": l1_res["grads_snapshot"],
        "grads_pcp": pcp_res["grads_snapshot"],
    }


def run_calibration_for_model(args: argparse.Namespace) -> dict[str, Any]:
    if not args.allow_unpinned_env:
        check_pinned_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("CUDA GPU required for calibration; use --allow-cpu only in tests")

    cal_pairs = FacePairs(args.calibration_dir, "train")
    if len(cal_pairs) != 8:
        raise ValueError(f"Expected 8 calibration pairs, got {len(cal_pairs)}")

    vgg_loss = VGG19PerceptualLoss(
        layer_indices=VGG19_LAYER_INDICES,
        pretrained=not args.untrained_vgg_for_test,
    ).to(device)

    def _model_loader() -> tuple[nn.Module, dict[str, Any]]:
        return load_track_a_model(
            args.architecture,
            args.checkpoint,
            args.fpn_checkpoint,
            args.upstream,
            device,
        )

    lr = ARCH_DEFAULTS[args.architecture]["lr"]
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    report: dict[str, Any] = {
        "architecture": args.architecture,
        "runtime_versions": runtime_versions(),
        "device": device_name,
        "calibration_dir": str(args.calibration_dir),
        "calibration_pairs_sha256": sha256_file(args.calibration_dir / "pairs.csv"),
        "calibration_count": len(cal_pairs),
        "c_min": C_MIN,
        "c_max": C_MAX,
        "target_ratio_reference": TARGET_RATIO_REFERENCE,
        "optimizer_steps": 0,
        "status": "OK",
    }

    try:
        cal = calibrate_with_loader(
            model_loader=_model_loader,
            cal_pairs=cal_pairs,
            vgg_loss=vgg_loss,
            device=device,
            lr=lr,
            seed=CALIBRATION_SEED,
            pass_order=("l1", "pcp"),
            monitor_hiface=(args.architecture == "hifacegan"),
            return_grads=False,
        )
        meta = cal.pop("meta")
        cal.pop("grads_l1", None)
        cal.pop("grads_pcp", None)
        hiface_exp_l1 = cal.pop("hiface_exp_l1", None)
        hiface_exp_pcp = cal.pop("hiface_exp_pcp", None)
        hiface_exp_merged = cal.pop("hiface_exp_merged", None)

        report.update(meta)
        report.update(cal)
        if args.architecture == "hifacegan" and hiface_exp_merged is not None:
            report["hifacegan_exp_instrumentation"] = hiface_exp_merged
            report["hifacegan_exp_instrumentation_l1"] = hiface_exp_l1
            report["hifacegan_exp_instrumentation_pcp"] = hiface_exp_pcp
            if hiface_exp_merged["overflow_confirmed"]:
                report["status"] = "HIFACE_LIP2D_EXP_OVERFLOW"
            elif (
                device.type == "cuda"
                and report["peak_vram_gb"] > HIFACE_T4_VRAM_LIMIT_GB
                and "T4" in report["device"]
            ):
                report["status"] = "HIFACE_T4_VRAM_EXCEEDED"

    except torch.cuda.OutOfMemoryError as exc:
        peak_vram = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        report["status"] = "CUDA_OOM_RECOMMEND_L4"
        report["error"] = str(exc)
        report["peak_vram_gb"] = round(peak_vram, 4)
    except FloatingPointError as exc:
        peak_vram = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        report["status"] = "HALTED_NONFINITE"
        report["error"] = str(exc)
        report["peak_vram_gb"] = round(peak_vram, 4)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def summarize_calibration(cal_files: list[Path], output: Path) -> dict[str, Any]:
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in cal_files]
    by_arch = {r["architecture"]: r for r in reports}
    missing = [m for m in ("sparnet", "hifacegan", "psfrgan") if m not in by_arch]
    if missing:
        raise ValueError(f"Missing calibration reports for: {missing}")

    blocked = {
        arch: by_arch[arch]["status"]
        for arch in ("sparnet", "hifacegan", "psfrgan")
        if by_arch[arch]["status"] != "OK"
    }
    valid_intervals = all(
        by_arch[m].get("lambda_min") is not None and by_arch[m].get("lambda_max") is not None
        for m in ("sparnet", "hifacegan", "psfrgan")
    )
    reference_035: dict[str, Any] = {}
    for m in ("sparnet", "hifacegan", "psfrgan"):
        r = by_arch[m]
        g_l1 = r.get("grad_norm_l1")
        g_pcp = r.get("grad_norm_pcp")
        if g_l1 is not None and g_pcp is not None and g_pcp > 0.0:
            lam_ref = r.get("lambda_ref_035") or (TARGET_RATIO_REFERENCE * g_l1 / g_pcp)
            reference_035[m] = {
                "lambda_ref_035": lam_ref,
                "effective_ratio": lam_ref * g_pcp / g_l1,
                "reference_only": True,
            }
        else:
            reference_035[m] = {"lambda_ref_035": None, "reference_only": True}

    if not valid_intervals or blocked:
        candidate_shared = None
        if valid_intervals:
            smin = max(by_arch[m]["lambda_min"] for m in ("sparnet", "hifacegan", "psfrgan"))
            smax = min(by_arch[m]["lambda_max"] for m in ("sparnet", "hifacegan", "psfrgan"))
            candidate_shared = [smin, smax]
        summary: dict[str, Any] = {
            "status": "STOPPED_CALIBRATION_GUARDRAIL" if blocked else "CALIBRATION_INVALID",
            "blocked_models": blocked,
            "c_min": C_MIN,
            "c_max": C_MAX,
            "target_ratio_reference": TARGET_RATIO_REFERENCE,
            "shared_interval": candidate_shared,
            "lambda_pcp_proposed": None,
            "reference_only_individual_lambda_035": reference_035,
            "optimizer_steps": 0,
            "models": by_arch,
        }
    else:
        shared_min = max(by_arch[m]["lambda_min"] for m in ("sparnet", "hifacegan", "psfrgan"))
        shared_max = min(by_arch[m]["lambda_max"] for m in ("sparnet", "hifacegan", "psfrgan"))
        if shared_min <= shared_max:
            lambda_pcp = math.sqrt(shared_min * shared_max)
            ratios = {
                m: lambda_pcp * by_arch[m]["grad_norm_pcp"] / by_arch[m]["grad_norm_l1"]
                for m in ("sparnet", "hifacegan", "psfrgan")
            }
            summary = {
                "status": "OK_INTERSECTION_FOUND",
                "c_min": C_MIN,
                "c_max": C_MAX,
                "target_ratio_reference": TARGET_RATIO_REFERENCE,
                "shared_interval": [shared_min, shared_max],
                "lambda_pcp_proposed": lambda_pcp,
                "effective_grad_ratios": ratios,
                "reference_only_individual_lambda_035": reference_035,
                "optimizer_steps": 0,
                "models": by_arch,
            }
        else:
            summary = {
                "status": "STOPPED_EMPTY_SHARED_LAMBDA",
                "c_min": C_MIN,
                "c_max": C_MAX,
                "target_ratio_reference": TARGET_RATIO_REFERENCE,
                "shared_interval": [shared_min, shared_max],
                "lambda_pcp_proposed": None,
                "reference_only_individual_lambda_035": reference_035,
                "optimizer_steps": 0,
                "models": by_arch,
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_verified_calibrated_lambda(
    summary_path: Path,
    architecture: str,
    *,
    expected_map: dict[str, float] | None = None,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Load and cross-check per-model lambda_pcp (target ratio 0.35) from calibration_summary.json."""
    if architecture not in ARCH_DEFAULTS:
        raise ValueError(f"Unknown architecture: {architecture}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Calibration summary not found: {summary_path}")

    summary_sha = sha256_file(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("optimizer_steps") != 0:
        raise ValueError(
            f"Expected zero-step calibration summary, got optimizer_steps={summary.get('optimizer_steps')}"
        )
    if abs(float(summary.get("target_ratio_reference", -1.0)) - TARGET_RATIO_REFERENCE) > tol:
        raise ValueError(
            f"Expected target_ratio_reference={TARGET_RATIO_REFERENCE}, got {summary.get('target_ratio_reference')}"
        )

    ref_section = summary.get("reference_only_individual_lambda_035", {})
    if architecture not in ref_section or ref_section[architecture].get("lambda_ref_035") is None:
        raise ValueError(f"Missing calibrated lambda_ref_035 for {architecture} in {summary_path}")

    model_entry = summary.get("models", {}).get(architecture, {})
    g_l1 = float(model_entry["grad_norm_l1"])
    g_pcp = float(model_entry["grad_norm_pcp"])
    if g_pcp <= 0.0 or not (math.isfinite(g_l1) and math.isfinite(g_pcp)):
        raise ValueError(f"Invalid calibration grad norms for {architecture}: {g_l1}, {g_pcp}")

    recomputed = TARGET_RATIO_REFERENCE * g_l1 / g_pcp
    lam = float(ref_section[architecture]["lambda_ref_035"])
    if abs(lam - recomputed) > tol:
        raise ValueError(
            f"Calibrated lambda mismatch vs grad norms for {architecture}: "
            f"stored={lam} vs recomputed={recomputed}"
        )

    expected_lookup = expected_map if expected_map is not None else EXPECTED_CALIBRATED_LAMBDA_035
    if architecture in expected_lookup and abs(lam - expected_lookup[architecture]) > tol:
        raise ValueError(
            f"Calibrated lambda {lam} != locked target {expected_lookup[architecture]} for {architecture}"
        )

    return {
        "architecture": architecture,
        "lambda_pcp": lam,
        "target_grad_ratio": TARGET_RATIO_REFERENCE,
        "effective_ratio_verified": lam * g_pcp / g_l1,
        "grad_norm_l1": g_l1,
        "grad_norm_pcp": g_pcp,
        "calibration_summary_path": str(summary_path),
        "calibration_summary_sha256": summary_sha,
    }


def _summarize_probe_steps(
    step_logs: list[dict[str, Any]],
    step_times: list[float],
    warmup_steps: int = WARMUP_STEPS_STEADY,
) -> dict[str, Any]:
    if not step_logs:
        return {
            "warmup_steps_excluded": 0,
            "steady_step_count": 0,
            "sec_per_step_mean_all": None,
            "sec_per_step_median_all": None,
            "sec_per_step_mean_steady": None,
            "sec_per_step_median_steady": None,
            "last_10_steps_mean": {
                "window_steps": [],
                "count": 0,
                "loss_l1_mean": None,
                "loss_pcp_raw_mean": None,
                "loss_total_mean": None,
            },
            "all_steps_mean": {
                "count": 0,
                "loss_l1_mean": None,
                "loss_pcp_raw_mean": None,
                "loss_total_mean": None,
            },
        }

    excluded = warmup_steps if len(step_times) > warmup_steps else 0
    steady_times = step_times[excluded:]
    last_k = step_logs[-10:]
    return {
        "warmup_steps_excluded": excluded,
        "steady_step_count": len(steady_times),
        "sec_per_step_mean_all": round(statistics.mean(step_times), 4),
        "sec_per_step_median_all": round(statistics.median(step_times), 4),
        "sec_per_step_mean_steady": round(statistics.mean(steady_times), 4),
        "sec_per_step_median_steady": round(statistics.median(steady_times), 4),
        "last_10_steps_mean": {
            "window_steps": [r["step"] for r in last_k],
            "count": len(last_k),
            "loss_l1_mean": statistics.mean(r["loss_l1"] for r in last_k),
            "loss_pcp_raw_mean": statistics.mean(r["loss_pcp_raw"] for r in last_k),
            "loss_total_mean": statistics.mean(r["loss_total"] for r in last_k),
        },
        "all_steps_mean": {
            "count": len(step_logs),
            "loss_l1_mean": statistics.mean(r["loss_l1"] for r in step_logs),
            "loss_pcp_raw_mean": statistics.mean(r["loss_pcp_raw"] for r in step_logs),
            "loss_total_mean": statistics.mean(r["loss_total"] for r in step_logs),
        },
    }


def execute_probe_optimizer_step(
    *,
    trainable: list[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    max_grad_norm: float = 1.0,
) -> dict[str, Any]:
    """Unscale, guard against non-finite gradients, and step optimizer only when finite."""
    scaler.unscale_(optimizer)
    grad_norm_pre_clip, nonfinite_grad = _grad_l2_norm(trainable)
    grad_finite = (not nonfinite_grad) and math.isfinite(grad_norm_pre_clip)
    prev_scale = float(scaler.get_scale())

    if not grad_finite:
        optimizer.zero_grad(set_to_none=True)
        return {
            "grad_norm_pre_clip": None,
            "grad_finite": False,
            "grad_clipped": False,
            "amp_scale_before": prev_scale,
            "amp_scale_after": prev_scale,
            "optimizer_step_skipped": True,
            "optimizer_step_executed": False,
            "halted_nonfinite_grad": True,
        }

    torch.nn.utils.clip_grad_norm_(
        trainable, max_norm=max_grad_norm, error_if_nonfinite=False
    )
    scaler.step(optimizer)
    scaler.update()
    new_scale = float(scaler.get_scale())
    skipped = new_scale < prev_scale
    if not skipped:
        scheduler.step()
    return {
        "grad_norm_pre_clip": grad_norm_pre_clip,
        "grad_finite": True,
        "grad_clipped": bool(grad_norm_pre_clip > max_grad_norm),
        "amp_scale_before": prev_scale,
        "amp_scale_after": new_scale,
        "optimizer_step_skipped": skipped,
        "optimizer_step_executed": not skipped,
        "halted_nonfinite_grad": False,
    }


def run_probe_loop(
    *,
    model: nn.Module,
    trainable: list[nn.Parameter],
    vgg_loss: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    lambda_pcp: float,
    device: torch.device,
    architecture: str,
    monitor: HiFaceExpMonitor,
    gpu_name: str,
    post_backward_hook: Any | None = None,
) -> dict[str, Any]:
    """Run guarded probe steps and halt before stepping optimizer on any non-finite gradient."""
    step_logs: list[dict[str, Any]] = []
    step_times: list[float] = []
    tier_counts: dict[str, int] = {}
    consecutive_skips = 0
    total_skips = 0
    halt_reason: str | None = None
    halted_at_step: int | None = None
    first_nonfinite_step: int | None = None
    status = "OK"
    current_step_idx = 0

    try:
        with monitor.attach(architecture == "hifacegan"):
            for step_idx, batch in enumerate(loader, start=1):
                current_step_idx = step_idx
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.monotonic()
                lr_t = batch["lr"].to(device, non_blocking=True)
                hr_t = batch["hr"].to(device, non_blocking=True)
                tier = batch["tier"][0]
                tier_counts[tier] = tier_counts.get(tier, 0) + 1

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    sr_t = model(lr_t)
                if not torch.isfinite(sr_t).all():
                    status = "HALTED_NONFINITE_OUTPUT"
                    halt_reason = f"Non-finite sr at probe step {step_idx}"
                    halted_at_step = step_idx
                    first_nonfinite_step = first_nonfinite_step or step_idx
                    break

                loss_l1 = F.l1_loss(sr_t.float(), hr_t.float())
                loss_pcp_raw = vgg_loss(sr_t, hr_t)
                loss_total = loss_l1 + lambda_pcp * loss_pcp_raw
                if not (
                    torch.isfinite(loss_l1)
                    and torch.isfinite(loss_pcp_raw)
                    and torch.isfinite(loss_total)
                ):
                    status = "HALTED_NONFINITE_LOSS"
                    halt_reason = f"Non-finite loss at probe step {step_idx}"
                    halted_at_step = step_idx
                    first_nonfinite_step = first_nonfinite_step or step_idx
                    break

                scaler.scale(loss_total).backward()
                if post_backward_hook is not None:
                    post_backward_hook(step_idx, model)

                step_exec = execute_probe_optimizer_step(
                    trainable=trainable,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    max_grad_norm=1.0,
                )
                if not step_exec["grad_finite"] and first_nonfinite_step is None:
                    first_nonfinite_step = step_idx
                skipped = bool(step_exec["optimizer_step_skipped"])
                if not skipped:
                    consecutive_skips = 0
                elif not step_exec["halted_nonfinite_grad"]:
                    consecutive_skips += 1
                    total_skips += 1

                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.monotonic() - t0
                step_times.append(dt)
                cur_peak_vram = (
                    torch.cuda.max_memory_allocated(device) / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )

                rec = {
                    "step": step_idx,
                    "id": batch["id"][0],
                    "tier": tier,
                    "loss_l1": float(loss_l1.item()),
                    "loss_pcp_raw": float(loss_pcp_raw.item()),
                    "loss_total": float(loss_total.item()),
                    "grad_norm": step_exec["grad_norm_pre_clip"],
                    "grad_finite": step_exec["grad_finite"],
                    "grad_clipped": step_exec["grad_clipped"],
                    "amp_scale_before": step_exec["amp_scale_before"],
                    "amp_scale": step_exec["amp_scale_after"],
                    "optimizer_step_skipped": skipped,
                    "optimizer_step_executed": step_exec["optimizer_step_executed"],
                    "consecutive_skips": consecutive_skips,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "seconds": round(dt, 4),
                    "peak_vram_gb": round(cur_peak_vram, 4),
                }
                step_logs.append(rec)

                # Non-finite gradient halts immediately before optimizer.step / scaler.step.
                if step_exec["halted_nonfinite_grad"]:
                    status = "HALTED_NONFINITE_GRAD"
                    halt_reason = (
                        f"Non-finite gradient detected before optimizer step at step {step_idx}"
                    )
                    halted_at_step = step_idx
                    break
                if architecture == "hifacegan" and monitor.exp_nonfinite_elems > 0:
                    status = "HALTED_HIFACE_LIP2D_EXP_OVERFLOW"
                    halt_reason = (
                        f"lip2d exp() produced {monitor.exp_nonfinite_elems} non-finite elements "
                        f"at step {step_idx}"
                    )
                    halted_at_step = step_idx
                    break
                if (
                    architecture == "hifacegan"
                    and "T4" in gpu_name
                    and cur_peak_vram > HIFACE_T4_VRAM_LIMIT_GB
                ):
                    status = "HALTED_HIFACE_T4_VRAM_EXCEEDED"
                    halt_reason = (
                        f"HiFaceGAN + VGG peak VRAM {cur_peak_vram:.4f} GiB > "
                        f"{HIFACE_T4_VRAM_LIMIT_GB} GiB on T4; recommend L4"
                    )
                    halted_at_step = step_idx
                    break
                if step_exec["amp_scale_after"] < 1.0:
                    status = "HALTED_AMP_SCALE_BELOW_ONE"
                    halt_reason = (
                        f"amp_scale dropped below 1.0 ({step_exec['amp_scale_after']}) "
                        f"at step {step_idx}"
                    )
                    halted_at_step = step_idx
                    break
                if consecutive_skips > MAX_CONSECUTIVE_AMP_SKIPS:
                    status = "HALTED_CONSECUTIVE_AMP_SKIPS"
                    halt_reason = (
                        f"Reached {consecutive_skips} consecutive AMP skipped steps at step {step_idx}"
                    )
                    halted_at_step = step_idx
                    break
    except torch.cuda.OutOfMemoryError as exc:
        status = "HALTED_CUDA_OOM"
        halt_reason = f"CUDA OOM during {architecture} probe at step {current_step_idx}: {exc}"
        halted_at_step = current_step_idx

    return {
        "status": status,
        "halt_reason": halt_reason,
        "halted_at_step": halted_at_step,
        "first_nonfinite_step": first_nonfinite_step,
        "total_skips": total_skips,
        "step_logs": step_logs,
        "step_times": step_times,
        "tier_counts": tier_counts,
        "optimizer_steps_completed": sum(1 for r in step_logs if r["optimizer_step_executed"]),
    }


def run_probe_for_model(args: argparse.Namespace) -> dict[str, Any]:
    if not args.allow_unpinned_env:
        check_pinned_environment()
    if args.max_steps < 1 or args.max_steps > MAX_PROBE_STEPS_B1:
        raise ValueError(f"B1 probe steps must be in [1, {MAX_PROBE_STEPS_B1}], got {args.max_steps}")

    cal_info: dict[str, Any] | None = None
    if args.calibration_summary is not None:
        cal_info = load_verified_calibrated_lambda(args.calibration_summary, args.architecture)
        lambda_pcp = float(cal_info["lambda_pcp"])
        if args.lambda_pcp is not None and abs(float(args.lambda_pcp) - lambda_pcp) > 1e-12:
            raise ValueError(
                f"--lambda-pcp {args.lambda_pcp} differs from verified calibration summary value {lambda_pcp}"
            )
    elif args.lambda_pcp is not None:
        lambda_pcp = float(args.lambda_pcp)
    else:
        raise ValueError("Either --calibration-summary or --lambda-pcp must be provided")

    if lambda_pcp <= 0.0:
        raise ValueError(f"lambda_pcp must be positive, got {lambda_pcp}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("CUDA GPU required for probe; use --allow-cpu only in tests")

    torch.manual_seed(2026)
    np.random.seed(2026)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(2026)
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    dataset = TrackBSourcePairs(
        args.manifest,
        args.sources,
        args.source_root,
        split="train",
        base_seed=202611,
        forced_tier=None,
    )
    order = epoch_permutation(len(dataset), epoch=0, perm_seed_base=2026)
    epoch_ds = EpochTrackBDataset(dataset, epoch=0)
    loader = DataLoader(
        Subset(epoch_ds, order[: args.max_steps]),
        batch_size=1,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model, meta = load_track_a_model(
        args.architecture,
        args.checkpoint,
        args.fpn_checkpoint,
        args.upstream,
        device,
    )
    fpn_hashes_before = (
        compute_model_state_hashes(model.parse_net) if hasattr(model, "parse_net") else None
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    vgg_loss = VGG19PerceptualLoss(
        layer_indices=VGG19_LAYER_INDICES,
        pretrained=not args.untrained_vgg_for_test,
    ).to(device)

    init_lr = ARCH_DEFAULTS[args.architecture]["lr"]
    optimizer = torch.optim.Adam(trainable, lr=init_lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=T_MAX_COSINE, eta_min=0.1 * init_lr
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda", init_scale=1024.0
    )

    monitor = HiFaceExpMonitor()
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    loop_res = run_probe_loop(
        model=model,
        trainable=trainable,
        vgg_loss=vgg_loss,
        loader=loader,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        lambda_pcp=lambda_pcp,
        device=device,
        architecture=args.architecture,
        monitor=monitor,
        gpu_name=gpu_name,
    )
    status = loop_res["status"]
    halt_reason = loop_res["halt_reason"]
    halted_at_step = loop_res["halted_at_step"]
    first_nonfinite_step = loop_res["first_nonfinite_step"]
    total_skips = loop_res["total_skips"]
    step_logs = loop_res["step_logs"]
    step_times = loop_res["step_times"]
    tier_counts = loop_res["tier_counts"]
    optimizer_steps_completed = loop_res["optimizer_steps_completed"]

    fpn_verification = None
    if args.architecture == "psfrgan" and hasattr(model, "parse_net"):
        fpn_hashes_after = compute_model_state_hashes(model.parse_net)
        fpn_frozen_ok = all(not p.requires_grad for p in model.parse_net.parameters())
        fpn_eval_ok = not model.parse_net.training
        fpn_unchanged = fpn_hashes_before == fpn_hashes_after
        fpn_verification = {
            "fpn_checkpoint": meta.get("fpn_checkpoint"),
            "fpn_checkpoint_sha256": meta.get("fpn_sha256"),
            "fpn_step": meta.get("fpn_step"),
            "all_requires_grad_false": fpn_frozen_ok,
            "eval_mode_preserved": fpn_eval_ok,
            "state_hashes_before": fpn_hashes_before,
            "state_hashes_after": fpn_hashes_after,
            "state_unchanged": fpn_unchanged,
        }
        if not (fpn_frozen_ok and fpn_eval_ok and fpn_unchanged):
            raise AssertionError("PSFRGAN parse_net (FPN) mutated or unfrozen during probe")

    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    step_stats = _summarize_probe_steps(step_logs, step_times, warmup_steps=WARMUP_STEPS_STEADY)
    summary = {
        **meta,
        "runtime_versions": runtime_versions(),
        "device": gpu_name,
        "status": status,
        "halt_reason": halt_reason,
        "halted_at_step": halted_at_step,
        "first_nonfinite_step": first_nonfinite_step,
        "loss_coefficient_origin": (
            "model_specific_calibrated_gradient_ratio_0.35"
            if cal_info is not None
            else "explicit_cli_lambda_pcp"
        ),
        "target_grad_ratio": TARGET_RATIO_REFERENCE if cal_info is not None else None,
        "calibrated_from_summary": cal_info["calibration_summary_path"] if cal_info else None,
        "calibration_summary_sha256": cal_info["calibration_summary_sha256"] if cal_info else None,
        "calibrated_not_tuned_on_val_or_test": True,
        "lambda_pcp": lambda_pcp,
        "init_lr": init_lr,
        "cos_eta_min": 0.1 * init_lr,
        "cos_t_max": T_MAX_COSINE,
        "grad_clip_max_norm": 1.0,
        "grad_norm_meaning": "pre_clip_l2_norm",
        "amp_init_scale": 1024.0,
        "max_steps_requested": args.max_steps,
        "steps_attempted": len(step_logs),
        "steps_completed": len(step_logs),
        "optimizer_steps_completed": optimizer_steps_completed,
        "total_skipped_steps": total_skips,
        "max_consecutive_skips": max((r["consecutive_skips"] for r in step_logs), default=0),
        "amp_scale_start": step_logs[0]["amp_scale_before"] if step_logs else None,
        "amp_scale_after_step_1": step_logs[0]["amp_scale"] if step_logs else None,
        "amp_scale_end": step_logs[-1]["amp_scale"] if step_logs else None,
        "peak_vram_gb": round(peak_vram_gb, 4),
        **step_stats,
        "all_outputs_and_losses_finite": (
            status not in ("HALTED_NONFINITE_OUTPUT", "HALTED_NONFINITE_LOSS")
        ),
        "all_grads_finite_every_step": all(r["grad_finite"] for r in step_logs),
        "all_grads_finite_on_unskipped": all(
            r["grad_finite"] for r in step_logs if not r["optimizer_step_skipped"]
        ),
        "tier_counts_seen": tier_counts,
        "fpn_verification": fpn_verification,
        "hifacegan_exp_instrumentation": monitor.summary() if args.architecture == "hifacegan" else None,
        "probe_checkpoints_saved": 0,
        "validation_metrics": 0,
        "test_inference": 0,
        "test_metrics": 0,
        "test_visuals": 0,
        "steps": step_logs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_cal = sub.add_parser("calibrate")
    p_cal.add_argument("--architecture", choices=("sparnet", "hifacegan", "psfrgan"), required=True)
    p_cal.add_argument("--checkpoint", type=Path, required=True)
    p_cal.add_argument("--fpn-checkpoint", type=Path)
    p_cal.add_argument("--upstream", type=Path)
    p_cal.add_argument("--calibration-dir", type=Path, required=True)
    p_cal.add_argument("--output", type=Path, required=True)
    p_cal.add_argument("--allow-cpu", action="store_true")
    p_cal.add_argument("--allow-unpinned-env", action="store_true")
    p_cal.add_argument("--untrained-vgg-for-test", action="store_true")

    p_sum = sub.add_parser("summarize-calibration")
    p_sum.add_argument("--inputs", nargs=3, type=Path, required=True)
    p_sum.add_argument("--output", type=Path, required=True)

    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--architecture", choices=("sparnet", "hifacegan", "psfrgan"), required=True)
    p_probe.add_argument("--checkpoint", type=Path, required=True)
    p_probe.add_argument("--fpn-checkpoint", type=Path)
    p_probe.add_argument("--upstream", type=Path)
    p_probe.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    p_probe.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    p_probe.add_argument("--source-root", type=Path, required=True)
    p_probe.add_argument("--lambda-pcp", type=float, default=None)
    p_probe.add_argument("--calibration-summary", type=Path, default=None)
    p_probe.add_argument("--max-steps", type=int, default=MAX_PROBE_STEPS_B1)
    p_probe.add_argument("--workers", type=int, default=2)
    p_probe.add_argument("--output", type=Path, required=True)
    p_probe.add_argument("--allow-cpu", action="store_true")
    p_probe.add_argument("--allow-unpinned-env", action="store_true")
    p_probe.add_argument("--untrained-vgg-for-test", action="store_true")

    args = parser.parse_args()
    if args.action == "calibrate":
        out = run_calibration_for_model(args)
    elif args.action == "summarize-calibration":
        out = summarize_calibration(args.inputs, args.output)
    else:
        out = run_probe_for_model(args)
    print(json.dumps({k: v for k, v in out.items() if k != "steps"}, indent=2))


if __name__ == "__main__":
    main()
