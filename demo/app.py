"""Gradio demo for 128x128 -> 512x512 face super-resolution using real checkpoints."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import sys
import time
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from face_sr.degradation import (  # noqa: E402
    HR_SIZE,
    LR_SIZE,
    TIER_SPECS,
    degrade_hr512_to_lr128_uint8,
    to_model_tensor_11,
)
from face_sr.evaluation import (  # noqa: E402
    bicubic,
    evaluate_sample,
    rgb_image,
)
from face_sr.hifacegan import make_hifacegan, per_image_batchnorm  # noqa: E402
from face_sr.metrics import make_lpips_metric  # noqa: E402
from face_sr.psfrgan import PSFRGANX4, make_psfr_generator, make_psfr_parse  # noqa: E402
from face_sr.sparnet import make_sparnet  # noqa: E402


MIN_REAL_LR_SIDE = 64

MODE_REAL_LR = "real_lr"
MODE_HR_REF = "hr_reference"
MODE_LABELS = {
    MODE_REAL_LR: "Phục hồi ảnh mờ",
    MODE_HR_REF: "Thử từ ảnh rõ",
}
MODE_HELP = {
    MODE_REAL_LR: "Dùng ảnh có cạnh ngắn từ 64 px; đặt khuôn mặt ở giữa khung hình.",
    MODE_HR_REF: "Dùng ảnh rõ từ 512 px; hệ thống tạo bản nhỏ 128×128 để phục hồi và đối chiếu ảnh gốc.",
}
LABEL_TO_MODE = {label: key for key, label in MODE_LABELS.items()}

DEGRADATION_CHOICES = [
    ("Nhẹ", "mild"),
    ("Vừa", "medium"),
    ("Nặng", "severe"),
    ("Chỉ thu nhỏ ảnh", "clean"),
]
DEG_LABEL_TO_KEY = {label: key for label, key in DEGRADATION_CHOICES}
DEG_KEY_TO_LABEL = {key: label for label, key in DEGRADATION_CHOICES}

HF_BN_SAVED = "saved"
HF_BN_PER_IMAGE = "per_image"
HF_BN_LABELS = {
    HF_BN_SAVED: "Mặc định",
    HF_BN_PER_IMAGE: "Cân chỉnh từng ảnh",
}
LABEL_TO_HF_BN = {label: key for key, label in HF_BN_LABELS.items()}

MODEL_ORDER = ("sparnet", "hifacegan", "psfrgan")
MODEL_DISPLAY_NAMES = {
    "bicubic": "Bicubic x4",
    "sparnet": "SPARNet-x4",
    "hifacegan": "HiFaceGAN-x4",
    "psfrgan": "PSFRGAN-x4",
}
DISPLAY_TO_MODEL_KEY = {
    "SPARNet-x4": "sparnet",
    "HiFaceGAN-x4": "hifacegan",
    "PSFRGAN-x4": "psfrgan",
}

MODEL_IDENTITY_SPECS = {
    "sparnet": {
        "expected_identity": "SPARNet-x4-L1",
        "expected_architecture": "sparnet",
    },
    "hifacegan": {
        "expected_identity": "HiFaceGAN-x4-L1",
        "expected_architecture": "hifacegan",
    },
    "psfrgan": {
        "expected_identity": "PSFRGAN-x4-L1",
        "expected_architecture": "psfrgan",
    },
}

TRACK_CHECKPOINT_DEFAULTS = {
    "track_b": {
        "sparnet": {
            "path": REPO_ROOT / "runs" / "checkpoints" / "track_b" / "sparnet_best.pt",
            "sha256": "78186797fe5c91166bf2df1a3d71c1b1c070ff964a0c07cdda154a4738695e07",
            "label": "B3 best step 21,000 (raw)",
        },
        "hifacegan": {
            "path": REPO_ROOT / "runs" / "checkpoints" / "track_b" / "hifacegan_best.pt",
            "sha256": "27ba110970a9087337eb85579fb056241e578b7c6bba5b0927ed65a5527dac98",
            "label": "B3 best step 25,000 (raw)",
        },
        "psfrgan": {
            "path": REPO_ROOT / "runs" / "checkpoints" / "track_b" / "psfrgan_best.pt",
            "sha256": "d52a492ad7c4476d33dbf2b95fcf318ec4654dd39f003948b8f7cbd98a44bc55",
            "label": "B3 best step 21,000 (raw, ParseNet + Generator)",
        },
        "fpn": None,
    },
    "track_a": {
        "sparnet": {
            "path": REPO_ROOT / "runs" / "checkpoints" / "track_a" / "sparnet_25k.pt",
            "sha256": "8f991195542340fba5f3f0bf5aaf8d44a30e32c57fb32a506467a1673b66c87a",
            "label": "Track A step 25,000 (raw L1)",
        },
        "hifacegan": {
            "path": REPO_ROOT / "runs" / "checkpoints" / "track_a" / "hifacegan_10k.pt",
            "sha256": "962d310bfb2ded572bf499a6c4e8169b3744d619b24067df3a7f442f3b0fefab",
            "label": "Track A stable step 10,000 (raw L1)",
        },
        "psfrgan": {
            "path": REPO_ROOT / "runs" / "checkpoints" / "track_a" / "psfrgan_10k.pt",
            "sha256": "3e25337d61ef348ed498e1853c9bf4e371db0812e14546b8ca5859f5871db9d5",
            "label": "Track A step 10,000 (raw L1, ParseNet + Generator)",
        },
        "fpn": {
            "path": REPO_ROOT / "runs" / "checkpoints" / "track_a" / "psfr_fpn_10k.pt",
            "sha256": "4d1b9bf8624c8b6d98b39e5d8e29c8aee5bada2220a6a178531ceeddf18bf43e",
            "label": "ParseNet FPN step 10,000 (tham chiếu)",
        },
    },
}


class DemoError(RuntimeError):
    """Base error for demo failures with user-friendly Vietnamese messages."""


class InputValidationError(DemoError):
    """Raised when uploaded/captured/pasted input does not satisfy size/mode rules."""


class CheckpointValidationError(DemoError):
    """Raised when a checkpoint file is missing, corrupted, or incompatible."""


@dataclass(frozen=True)
class LoadedCheckpointInfo:
    model_key: str
    display_name: str
    path: Path
    sha256: str
    step_label: str
    weight_type: str
    architecture: str


@dataclass(frozen=True)
class PreprocessedInput:
    mode: str
    prepared_image: Image.Image
    original_size: tuple[int, int]
    cropped_size: tuple[int, int]
    final_size: tuple[int, int]
    note: str


@dataclass(frozen=True)
class DemoInferenceResult:
    mode: str
    preprocessing: PreprocessedInput
    lr_image: Image.Image
    lr_zoom_image: Image.Image
    hr_image: Image.Image | None
    outputs: dict[str, Image.Image]
    composite_banner: Image.Image
    metrics_rows: list[list[Any]]


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise DemoError(
                "Bạn đã chọn --device cuda nhưng CUDA không khả dụng trong môi trường hiện tại. "
                "Hãy chuyển sang --device cpu hoặc kiểm tra driver/PyTorch CUDA."
            )
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    raise DemoError(f"Thiết bị không hợp lệ: {device_arg!r} (chỉ hỗ trợ auto, cuda, cpu).")


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(key.startswith("module.") for key in state_dict):
        return state_dict
    return {
        (key[len("module.") :] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }


def _extract_step_label(ckpt: dict[str, Any]) -> str:
    if ckpt.get("adaptation_step") is not None:
        return f"B3 adaptation step {ckpt['adaptation_step']:,}"
    if ckpt.get("step") is not None:
        return f"step {ckpt['step']:,}"
    return "không rõ step"


def _detect_weight_type(ckpt: dict[str, Any]) -> str:
    if ckpt.get("ema_state") is not None or ckpt.get("has_ema"):
        raise CheckpointValidationError(
            "Checkpoint chứa trọng số EMA nhưng giao thức dự án chỉ kiểm chứng trọng số raw (model_state)."
        )
    if "model_state" not in ckpt or not isinstance(ckpt["model_state"], dict):
        raise CheckpointValidationError(
            "Checkpoint không có trường 'model_state' dạng dict hợp lệ."
        )
    return "raw (model_state)"


def load_verified_model(
    model_key: str,
    ckpt_path: Path,
    *,
    device: torch.device,
    expected_sha256: str | None = None,
    fpn_ckpt_path: Path | None = None,
) -> tuple[torch.nn.Module, LoadedCheckpointInfo]:
    """Load and strictly verify a checkpoint, weight type, architecture, and weights."""
    if model_key not in MODEL_IDENTITY_SPECS:
        raise CheckpointValidationError(f"Mô hình không được hỗ trợ: {model_key}")
    spec = MODEL_IDENTITY_SPECS[model_key]
    resolved_path = Path(ckpt_path)
    if not resolved_path.is_file():
        raise CheckpointValidationError(
            f"Không tìm thấy checkpoint cho {MODEL_DISPLAY_NAMES[model_key]} tại: {resolved_path}. "
            "Hãy tải checkpoint về runs/checkpoints/ hoặc truyền đúng đường dẫn qua CLI."
        )

    actual_sha = compute_sha256(resolved_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise CheckpointValidationError(
            f"SHA-256 của checkpoint {MODEL_DISPLAY_NAMES[model_key]} không khớp bản đã khóa "
            f"(thực tế {actual_sha[:12]}..., kỳ vọng {expected_sha256[:12]}...). "
            "Dùng --allow-unverified-sha nếu bạn cố ý nạp checkpoint tùy chỉnh."
        )

    try:
        ckpt = torch.load(resolved_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointValidationError(
            f"Không thể đọc tệp checkpoint {resolved_path}: {exc}"
        ) from exc

    if not isinstance(ckpt, dict):
        raise CheckpointValidationError(
            f"Định dạng checkpoint {resolved_path} phải là dict, nhận được {type(ckpt).__name__}."
        )

    weight_type = _detect_weight_type(ckpt)
    identity = ckpt.get("identity")
    if not isinstance(identity, dict) or "model" not in identity:
        raise CheckpointValidationError(
            f"Checkpoint {resolved_path} thiếu metadata 'identity.model' để xác minh đúng kiến trúc."
        )
    if identity["model"] != spec["expected_identity"]:
        raise CheckpointValidationError(
            f"Checkpoint không tương thích cho {MODEL_DISPLAY_NAMES[model_key]}: "
            f"identity.model là {identity['model']!r}, cần {spec['expected_identity']!r}."
        )
    arch_field = ckpt.get("architecture")
    if arch_field is not None and arch_field != spec["expected_architecture"]:
        raise CheckpointValidationError(
            f"Trường architecture={arch_field!r} không khớp với {spec['expected_architecture']!r}."
        )

    model_args = dict(identity.get("model_args") or {})
    state_dict = _strip_module_prefix(ckpt["model_state"])

    try:
        if model_key == "sparnet":
            model = make_sparnet(**model_args)
        elif model_key == "hifacegan":
            model = make_hifacegan(**model_args)
        else:
            parse_net = make_psfr_parse()
            generator = make_psfr_generator(**model_args)
            model = PSFRGANX4(parse_net, generator)

        has_combined_psfr = (
            model_key == "psfrgan"
            and any(k.startswith("parse_net.") for k in state_dict)
            and any(k.startswith("generator.") for k in state_dict)
        )
        if model_key == "psfrgan" and not has_combined_psfr:
            if fpn_ckpt_path is None or not Path(fpn_ckpt_path).is_file():
                raise CheckpointValidationError(
                    "Checkpoint PSFRGAN chỉ chứa generator mà không có parse_net.*. "
                    "Hãy truyền --fpn-ckpt trỏ tới psfr_fpn_10k.pt hoặc dùng checkpoint kết hợp đầy đủ."
                )
            fpn_ckpt = torch.load(fpn_ckpt_path, map_location="cpu", weights_only=False)
            if not isinstance(fpn_ckpt, dict) or "model_state" not in fpn_ckpt:
                raise CheckpointValidationError(
                    f"Checkpoint FPN {fpn_ckpt_path} không hợp lệ."
                )
            fpn_identity = fpn_ckpt.get("identity", {}).get("model")
            if fpn_identity not in {None, "PSFR-FPN-x4"}:
                raise CheckpointValidationError(
                    f"Checkpoint FPN có identity={fpn_identity!r}, không phải PSFR-FPN-x4."
                )
            model.parse_net.load_state_dict(
                _strip_module_prefix(fpn_ckpt["model_state"]), strict=True
            )
            gen_state = {
                (k[len("generator.") :] if k.startswith("generator.") else k): v
                for k, v in state_dict.items()
            }
            model.generator.load_state_dict(gen_state, strict=True)
        else:
            model.load_state_dict(state_dict, strict=True)
    except CheckpointValidationError:
        raise
    except Exception as exc:
        raise CheckpointValidationError(
            f"Trọng số trong {resolved_path.name} không tương thích với kiến trúc "
            f"{MODEL_DISPLAY_NAMES[model_key]}: {exc}"
        ) from exc

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model = model.to(device)

    info = LoadedCheckpointInfo(
        model_key=model_key,
        display_name=MODEL_DISPLAY_NAMES[model_key],
        path=resolved_path,
        sha256=actual_sha,
        step_label=_extract_step_label(ckpt),
        weight_type=weight_type,
        architecture=spec["expected_architecture"],
    )
    return model, info


def preprocess_input_image(image: Image.Image | None, mode: str) -> PreprocessedInput:
    """Validate dimensions and center-crop/resize inputs explicitly without hiding distortion."""
    if image is None:
        raise InputValidationError("Hãy tải, dán hoặc chụp một ảnh để bắt đầu.")
    if mode not in {MODE_REAL_LR, MODE_HR_REF}:
        raise InputValidationError(f"Chế độ xử lý không hợp lệ: {mode!r}")

    rgb = ImageOps.exif_transpose(image).convert("RGB")
    orig_w, orig_h = rgb.size
    if orig_w <= 0 or orig_h <= 0:
        raise InputValidationError("Ảnh đầu vào rỗng hoặc bị lỗi kích thước.")

    short_side = min(orig_w, orig_h)
    target_size = LR_SIZE if mode == MODE_REAL_LR else HR_SIZE
    min_allowed = MIN_REAL_LR_SIDE if mode == MODE_REAL_LR else HR_SIZE

    if short_side < min_allowed:
        raise InputValidationError(
            f"Ảnh {orig_w}×{orig_h} px quá nhỏ. Chế độ {MODE_LABELS[mode]} "
            f"cần ảnh có cạnh ngắn từ {min_allowed} px."
        )

    actions: list[str] = []
    working = rgb
    cropped_size = (orig_w, orig_h)
    if orig_w != orig_h:
        left = (orig_w - short_side) // 2
        top = (orig_h - short_side) // 2
        working = working.crop((left, top, left + short_side, top + short_side))
        cropped_size = (short_side, short_side)
        actions.append(f"cắt vuông ở giữa từ {orig_w}×{orig_h} -> {short_side}×{short_side} px")

    if working.size != (target_size, target_size):
        working = working.resize((target_size, target_size), Image.Resampling.BICUBIC)
        actions.append(f"đưa về {target_size}×{target_size} px")

    if not actions:
        note = f"Giữ nguyên {target_size}×{target_size} px."
    else:
        note = "Ảnh được " + " rồi ".join(actions) + "."

    return PreprocessedInput(
        mode=mode,
        prepared_image=working,
        original_size=(orig_w, orig_h),
        cropped_size=cropped_size,
        final_size=(target_size, target_size),
        note=note,
    )


def _tensor01_from_model_output(pred_raw: torch.Tensor) -> torch.Tensor:
    return ((pred_raw + 1.0) / 2.0).clamp(0.0, 1.0)


def build_composite_banner(panels: list[tuple[str, Image.Image]]) -> Image.Image:
    """Render all aligned 512x512 panels side by side into a single PNG banner."""
    tile_w, tile_h = 256, 256
    header_h = 34
    pad = 10
    total_w = pad + len(panels) * (tile_w + pad)
    total_h = header_h + tile_h + pad
    banner = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(banner)
    font = ImageFont.load_default()

    for idx, (label, img) in enumerate(panels):
        x = pad + idx * (tile_w + pad)
        draw.text((x + 4, 10), label, fill=(25, 30, 40), font=font)
        resized = img.resize(
            (tile_w, tile_h),
            Image.Resampling.NEAREST if "LR 128" in label else Image.Resampling.BICUBIC,
        )
        banner.paste(resized, (x, header_h))
        draw.rectangle((x, header_h, x + tile_w - 1, header_h + tile_h - 1), outline=(210, 215, 224))
    return banner


class FaceSRDemoEngine:
    """Stateful inference engine holding verified models for Bicubic/SPARNet/HiFaceGAN/PSFRGAN."""

    def __init__(
        self,
        *,
        track: str,
        device: torch.device,
        models: dict[str, torch.nn.Module],
        checkpoints: dict[str, LoadedCheckpointInfo],
        lpips_metric: Any | None = None,
    ):
        self.track = track
        self.device = device
        self.models = models
        self.checkpoints = checkpoints
        self.lpips_metric = lpips_metric

    @classmethod
    def from_paths(
        cls,
        *,
        track: str,
        device: torch.device,
        checkpoint_overrides: dict[str, Path | None] | None = None,
        fpn_override: Path | None = None,
        verify_sha: bool = True,
        enable_lpips: bool = False,
    ) -> tuple["FaceSRDemoEngine", str]:
        if track not in TRACK_CHECKPOINT_DEFAULTS:
            raise DemoError(f"Track không hợp lệ: {track!r}")
        defaults = TRACK_CHECKPOINT_DEFAULTS[track]
        overrides = checkpoint_overrides or {}

        models: dict[str, torch.nn.Module] = {}
        checkpoints: dict[str, LoadedCheckpointInfo] = {}
        for key in MODEL_ORDER:
            default_spec = defaults[key]
            override_path = overrides.get(key)
            ckpt_path = override_path if override_path is not None else default_spec["path"]
            expected_sha = (
                default_spec["sha256"]
                if (verify_sha and override_path is None)
                else None
            )
            fpn_path = fpn_override
            if fpn_path is None and defaults.get("fpn") is not None:
                fpn_path = defaults["fpn"]["path"]
            model, info = load_verified_model(
                key,
                ckpt_path,
                device=device,
                expected_sha256=expected_sha,
                fpn_ckpt_path=fpn_path,
            )
            models[key] = model
            checkpoints[key] = info

        lpips_metric = None
        lpips_note = "LPIPS: tắt (chỉ tính PSNR/SSIM RGB crop 4 px)."
        if enable_lpips:
            try:
                lpips_metric = make_lpips_metric(device=device)
                lpips_note = "LPIPS (AlexNet v0.1): đã bật."
            except Exception as exc:
                lpips_note = (
                    f"LPIPS không khả dụng trong môi trường hiện tại ({exc}); chỉ dùng PSNR/SSIM."
                )

        return cls(
            track=track,
            device=device,
            models=models,
            checkpoints=checkpoints,
            lpips_metric=lpips_metric,
        ), lpips_note

    def run_inference(
        self,
        image: Image.Image | None,
        *,
        mode: str,
        selected_models: list[str],
        degradation_key: str = "medium",
        degradation_seed: int = 40201,
        hifacegan_bn_mode: str = HF_BN_SAVED,
        include_metrics: bool = True,
    ) -> DemoInferenceResult:
        if not selected_models:
            raise InputValidationError("Hãy chọn ít nhất một mô hình.")
        for key in selected_models:
            if key not in self.models:
                raise DemoError(f"Mô hình {key!r} chưa được nạp trong engine.")
        if hifacegan_bn_mode not in {HF_BN_SAVED, HF_BN_PER_IMAGE}:
            raise DemoError(f"Chế độ BatchNorm không hợp lệ: {hifacegan_bn_mode!r}")

        prep = preprocess_input_image(image, mode)
        hr_image: Image.Image | None = None
        hr_tensor_11: torch.Tensor | None = None

        if mode == MODE_REAL_LR:
            lr_image = prep.prepared_image
        else:
            if degradation_key != "clean" and degradation_key not in TIER_SPECS:
                raise DemoError("Hãy chọn một mức làm mờ ảnh.")
            hr_image = prep.prepared_image
            lr_image, _ = degrade_hr512_to_lr128_uint8(
                hr_image,
                base_seed=int(degradation_seed),
                epoch=0,
                image_id="demo:input",
                forced_tier=degradation_key,
            )
            if include_metrics:
                hr_tensor_11 = to_model_tensor_11(hr_image)

        # Single shared LR tensor fed identically to Bicubic baseline and all selected models.
        lr_tensor_11 = to_model_tensor_11(lr_image)
        lr_zoom_image = lr_image.resize((HR_SIZE, HR_SIZE), Image.Resampling.NEAREST)

        outputs: dict[str, Image.Image] = {}
        metrics_by_key: dict[str, dict[str, Any]] = {}

        with torch.inference_mode():
            # Always run Bicubic baseline on the shared LR input.
            if hr_tensor_11 is not None:
                bic_scored = evaluate_sample(
                    lr_tensor_11,
                    hr_tensor_11,
                    model=None,
                    device=self.device,
                    sample_id="demo:bicubic",
                    lpips_metric=self.lpips_metric,
                    allow_perfect_psnr=True,
                )
                outputs["bicubic"] = rgb_image(bic_scored.prediction)
                metrics_by_key["bicubic"] = {
                    "psnr": bic_scored.metrics["psnr_rgb"],
                    "ssim": bic_scored.metrics["ssim_rgb"],
                    "lpips": bic_scored.metrics.get("lpips"),
                    "ms": bic_scored.inference_ms,
                    "status": "Baseline (nội suy)",
                }
            else:
                t0 = time.perf_counter()
                bic_pred_11 = bicubic(lr_tensor_11)
                bic_ms = (time.perf_counter() - t0) * 1000.0
                outputs["bicubic"] = rgb_image(_tensor01_from_model_output(bic_pred_11))
                if include_metrics:
                    metrics_by_key["bicubic"] = {
                        "psnr": None,
                        "ssim": None,
                        "lpips": None,
                        "ms": bic_ms,
                        "status": "Baseline (LR thật)",
                    }

            for key in MODEL_ORDER:
                if key not in selected_models:
                    continue
                model = self.models[key]
                def _run_one() -> tuple[Image.Image, float, dict[str, float] | None]:
                    if hr_tensor_11 is not None:
                        scored = evaluate_sample(
                            lr_tensor_11,
                            hr_tensor_11,
                            model=model,
                            device=self.device,
                            sample_id=f"demo:{key}",
                            lpips_metric=self.lpips_metric,
                            allow_perfect_psnr=True,
                        )
                        return (
                            rgb_image(scored.prediction),
                            scored.inference_ms,
                            scored.metrics,
                        )
                    if include_metrics and self.device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    pred_raw = model(lr_tensor_11[None].to(self.device))[0]
                    if include_metrics and self.device.type == "cuda":
                        torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    pred_cpu = pred_raw.cpu()
                    if not torch.isfinite(pred_cpu).all():
                        raise FloatingPointError(
                            f"Đầu ra của {MODEL_DISPLAY_NAMES[key]} chứa giá trị NaN/Inf."
                        )
                    return rgb_image(_tensor01_from_model_output(pred_cpu)), elapsed_ms, None

                if key == "hifacegan" and hifacegan_bn_mode == HF_BN_PER_IMAGE:
                    with per_image_batchnorm(model):
                        out_img, elapsed_ms, raw_metrics = _run_one()
                else:
                    out_img, elapsed_ms, raw_metrics = _run_one()

                outputs[key] = out_img
                if not include_metrics:
                    continue

                short_step = self.checkpoints[key].step_label.replace("B3 adaptation step ", "B3 step ")
                status_note = f"{short_step} | raw"
                if key == "hifacegan":
                    bn_note = "Per-img BN" if hifacegan_bn_mode == HF_BN_PER_IMAGE else "Saved BN"
                    status_note = f"{status_note} | {bn_note}"
                metrics_by_key[key] = {
                    "psnr": raw_metrics["psnr_rgb"] if raw_metrics else None,
                    "ssim": raw_metrics["ssim_rgb"] if raw_metrics else None,
                    "lpips": raw_metrics.get("lpips") if raw_metrics else None,
                    "ms": elapsed_ms,
                    "status": status_note,
                }

        bicubic_metrics = metrics_by_key.get("bicubic", {})
        metrics_rows: list[list[Any]] = []
        for key, row in metrics_by_key.items():
            if row["psnr"] is None:
                psnr_str = "N/A (LR thật)"
                ssim_str = "N/A (LR thật)"
                d_psnr = "—"
                d_ssim = "—"
            else:
                bic_psnr = bicubic_metrics["psnr"]
                bic_ssim = bicubic_metrics["ssim"]
                psnr_str = "inf" if math.isinf(row["psnr"]) else f"{row['psnr']:.4f}"
                ssim_str = f"{row['ssim']:.4f}"
                if key == "bicubic":
                    d_psnr = "0.0000"
                    d_ssim = "0.0000"
                elif math.isinf(row["psnr"]) or math.isinf(bic_psnr):
                    d_psnr = "N/A"
                    d_ssim = f"{row['ssim'] - bic_ssim:+.4f}"
                else:
                    d_psnr = f"{row['psnr'] - bic_psnr:+.4f}"
                    d_ssim = f"{row['ssim'] - bic_ssim:+.4f}"
            metrics_rows.append(
                [
                    MODEL_DISPLAY_NAMES[key],
                    psnr_str,
                    ssim_str,
                    d_psnr,
                    d_ssim,
                    f"{row['ms']:.2f}",
                    row["status"],
                ]
            )

        banner_panels: list[tuple[str, Image.Image]] = [("LR 128x128", lr_zoom_image)]
        for key, output in outputs.items():
            banner_panels.append((MODEL_DISPLAY_NAMES[key], output))
        if hr_image is not None:
            banner_panels.append(("HR 512x512", hr_image))
        composite_banner = build_composite_banner(banner_panels)

        return DemoInferenceResult(
            mode=mode,
            preprocessing=prep,
            lr_image=lr_image,
            lr_zoom_image=lr_zoom_image,
            hr_image=hr_image,
            outputs=outputs,
            composite_banner=composite_banner,
            metrics_rows=metrics_rows,
        )


def build_app(engine: FaceSRDemoEngine) -> gr.Blocks:
    """Build the visual comparison interface."""
    with gr.Blocks(title="Siêu phân giải ảnh khuôn mặt") as demo:
        gr.Markdown(
            "# Siêu phân giải ảnh khuôn mặt\n"
            "Tải, dán hoặc chụp ảnh khuôn mặt để làm nét từ 128×128 lên 512×512."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    value=None,
                    type="pil",
                    image_mode="RGB",
                    sources=["upload", "webcam", "clipboard"],
                    label="Ảnh đầu vào",
                    height=260,
                )
                mode_radio = gr.Radio(
                    choices=[MODE_LABELS[MODE_REAL_LR], MODE_LABELS[MODE_HR_REF]],
                    value=MODE_LABELS[MODE_REAL_LR],
                    label="Bạn muốn thử gì?",
                )
                mode_help = gr.Markdown(MODE_HELP[MODE_REAL_LR])
                with gr.Group(visible=False) as hr_controls:
                    degradation_dropdown = gr.Dropdown(
                        choices=list(DEG_LABEL_TO_KEY),
                        value=DEG_KEY_TO_LABEL["medium"],
                        label="Mức làm mờ và nhiễu",
                    )

                model_selector = gr.CheckboxGroup(
                    choices=[MODEL_DISPLAY_NAMES[k] for k in MODEL_ORDER],
                    value=[MODEL_DISPLAY_NAMES[k] for k in MODEL_ORDER],
                    label="Mô hình muốn xem",
                    info="Bicubic luôn hiển thị để đối chiếu.",
                )
                run_btn = gr.Button("Phục hồi ảnh", variant="primary")
                status_box = gr.Markdown("")
                with gr.Accordion("Tùy chọn nâng cao", open=False):
                    hiface_bn_radio = gr.Radio(
                        choices=list(LABEL_TO_HF_BN),
                        value=HF_BN_LABELS[HF_BN_SAVED],
                        label="Cân chỉnh HiFaceGAN",
                        info="Bật cân chỉnh từng ảnh nếu kết quả HiFaceGAN bị sáng gắt hoặc lệch màu.",
                    )
                    seed_number = gr.Number(
                        value=40201,
                        precision=0,
                        label="Mã mẫu thử",
                        info="Giữ nguyên số này để tạo lại cùng một ảnh thử.",
                        visible=False,
                    )

            with gr.Column(scale=2):
                with gr.Row():
                    out_lr = gr.Image(label="Ảnh nhỏ 128px", type="pil", format="png", height=230)
                    out_bicubic = gr.Image(label="Bicubic", type="pil", format="png", height=230)
                    out_hr = gr.Image(label="Ảnh gốc 512px", type="pil", format="png", height=230, visible=False)
                with gr.Row():
                    out_sparnet = gr.Image(label="SPARNet-x4", type="pil", format="png", height=230)
                    out_hifacegan = gr.Image(label="HiFaceGAN-x4", type="pil", format="png", height=230)
                    out_psfrgan = gr.Image(label="PSFRGAN-x4", type="pil", format="png", height=230)
                with gr.Accordion("Ảnh ghép so sánh", open=False):
                    out_banner = gr.Image(type="pil", format="png", show_label=False, height=220)

        image_outputs = [out_lr, out_bicubic, out_hr, out_sparnet, out_hifacegan, out_psfrgan, out_banner]

        def _toggle_hr_controls(mode_label: str) -> tuple[Any, ...]:
            mode_key = LABEL_TO_MODE.get(mode_label, MODE_REAL_LR)
            show_reference = mode_key == MODE_HR_REF
            return (
                gr.update(visible=show_reference),
                gr.update(visible=show_reference),
                MODE_HELP[mode_key],
                gr.update(value=None, visible=show_reference),
            )

        mode_radio.change(
            fn=_toggle_hr_controls,
            inputs=[mode_radio],
            outputs=[hr_controls, seed_number, mode_help, out_hr],
        )

        def _predict(
            image: Image.Image | None,
            mode_label: str,
            deg_label: str,
            seed_val: float | int,
            selected_labels: list[str],
            hf_bn_label: str,
        ) -> tuple[Any, ...]:
            mode_key = LABEL_TO_MODE.get(mode_label, MODE_REAL_LR)
            deg_key = DEG_LABEL_TO_KEY.get(deg_label, "medium")
            hf_bn_key = LABEL_TO_HF_BN.get(hf_bn_label, HF_BN_SAVED)
            selected_keys = [
                DISPLAY_TO_MODEL_KEY[lbl]
                for lbl in (selected_labels or [])
                if lbl in DISPLAY_TO_MODEL_KEY
            ]
            try:
                result = engine.run_inference(
                    image,
                    mode=mode_key,
                    selected_models=selected_keys,
                    degradation_key=deg_key,
                    degradation_seed=int(seed_val if seed_val is not None else 40201),
                    hifacegan_bn_mode=hf_bn_key,
                    include_metrics=False,
                )
            except DemoError as exc:
                return (None,) * len(image_outputs) + (str(exc),)
            except Exception as exc:
                print(f"Lỗi khi phục hồi ảnh: {exc}", file=sys.stderr)
                return (None,) * len(image_outputs) + ("Không thể phục hồi ảnh. Hãy thử lại.",)

            return (
                result.lr_zoom_image,
                result.outputs.get("bicubic"),
                result.hr_image,
                result.outputs.get("sparnet"),
                result.outputs.get("hifacegan"),
                result.outputs.get("psfrgan"),
                result.composite_banner,
                f"Đã phục hồi ảnh. {result.preprocessing.note}",
            )

        run_btn.click(
            fn=_predict,
            inputs=[
                input_image,
                mode_radio,
                degradation_dropdown,
                seed_number,
                model_selector,
                hiface_bn_radio,
            ],
            outputs=[*image_outputs, status_box],
        )

    return demo


def _default_verify_image_path() -> Path | None:
    candidates = [
        REPO_ROOT / "runs" / "report_samples" / "test_medium" / "hr" / "celebamask_hq__15535.png",
        REPO_ROOT / "runs" / "report_samples" / "test_medium" / "lr" / "celebamask_hq__15535.png",
        REPO_ROOT / "data" / "CelebAMask-HQ" / "CelebA-HQ-img" / "15535.jpg",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def run_headless_verification(engine: FaceSRDemoEngine, image_path: Path | None) -> int:
    """Exercise valid HR/LR runs and an expected error case directly via real checkpoints."""
    target_path = image_path or _default_verify_image_path()
    if target_path is None or not target_path.is_file():
        print(
            "ERROR: Không tìm thấy ảnh mẫu để chạy --headless-verify. "
            "Hãy truyền --verify-image <đường dẫn ảnh >= 512px>.",
            file=sys.stderr,
        )
        return 1

    with Image.open(target_path) as opened:
        raw_img = opened.copy()

    print(f"[verify] image={target_path} size={raw_img.size} track={engine.track} device={engine.device}")
    for key in MODEL_ORDER:
        info = engine.checkpoints[key]
        print(
            f"[verify] loaded {info.display_name}: path={info.path} "
            f"step='{info.step_label}' weight='{info.weight_type}' sha256={info.sha256[:16]}..."
        )

    if min(raw_img.size) >= HR_SIZE:
        hr_res = engine.run_inference(
            raw_img,
            mode=MODE_HR_REF,
            selected_models=list(MODEL_ORDER),
            degradation_key="medium",
            degradation_seed=40201,
            hifacegan_bn_mode=HF_BN_SAVED,
        )
        print("[verify] HR_REFERENCE medium metrics:")
        for row in hr_res.metrics_rows:
            print("  ", row)
    else:
        print(f"[verify] skipped HR_REFERENCE (image smaller than {HR_SIZE}px)")

    lr_sample = raw_img.resize((LR_SIZE, LR_SIZE), Image.Resampling.BICUBIC)
    lr_res = engine.run_inference(
        lr_sample,
        mode=MODE_REAL_LR,
        selected_models=list(MODEL_ORDER),
        hifacegan_bn_mode=HF_BN_PER_IMAGE,
    )
    print(f"[verify] REAL_LR (128x128, HiFaceGAN per-image BN): hr_image={lr_res.hr_image}")
    for row in lr_res.metrics_rows:
        print("  ", row)

    tiny = Image.new("RGB", (32, 32), (120, 120, 120))
    try:
        engine.run_inference(tiny, mode=MODE_REAL_LR, selected_models=["psfrgan"])
        print("[verify] ERROR: tiny 32x32 image should have failed validation", file=sys.stderr)
        return 1
    except InputValidationError as exc:
        print(f"[verify] expected error caught cleanly: {exc}")

    print("[verify] PASS")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gradio demo cho bài toán Siêu phân giải Khuôn mặt 128x128 -> 512x512."
    )
    parser.add_argument(
        "--track",
        choices=["track_b", "track_a"],
        default="track_b",
        help="Chọn bộ checkpoint mặc định: track_b (mặc định) hoặc track_a.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Thiết bị suy luận: auto (ưu tiên CUDA), cuda, hoặc cpu.",
    )
    parser.add_argument("--sparnet-ckpt", type=Path, default=None, help="Đường dẫn checkpoint SPARNet-x4.")
    parser.add_argument("--hifacegan-ckpt", type=Path, default=None, help="Đường dẫn checkpoint HiFaceGAN-x4.")
    parser.add_argument("--psfrgan-ckpt", type=Path, default=None, help="Đường dẫn checkpoint PSFRGAN-x4.")
    parser.add_argument("--fpn-ckpt", type=Path, default=None, help="Đường dẫn ParseNet FPN (nếu checkpoint generator tách rời).")
    parser.add_argument(
        "--allow-unverified-sha",
        action="store_true",
        help="Bỏ qua kiểm tra SHA-256 cố định (vẫn kiểm tra đúng identity và strict state_dict).",
    )
    parser.add_argument(
        "--enable-lpips",
        action="store_true",
        help="Tính thêm LPIPS khi chạy --headless-verify.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ bind cho Gradio server.")
    parser.add_argument("--port", type=int, default=7860, help="Cổng TCP cho Gradio server.")
    parser.add_argument(
        "--headless-verify",
        action="store_true",
        help="Chạy kiểm thử không giao diện bằng checkpoint thật rồi thoát.",
    )
    parser.add_argument(
        "--verify-image",
        type=Path,
        default=None,
        help="Đường dẫn ảnh đầu vào dùng cho --headless-verify.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        device = resolve_device(args.device)
        engine, lpips_note = FaceSRDemoEngine.from_paths(
            track=args.track,
            device=device,
            checkpoint_overrides={
                "sparnet": args.sparnet_ckpt,
                "hifacegan": args.hifacegan_ckpt,
                "psfrgan": args.psfrgan_ckpt,
            },
            fpn_override=args.fpn_ckpt,
            verify_sha=not args.allow_unverified_sha,
            enable_lpips=args.enable_lpips and args.headless_verify,
        )
    except DemoError as exc:
        print(f"LỖI KHỞI TẠO DEMO: {exc}", file=sys.stderr)
        return 1

    if args.headless_verify:
        if args.enable_lpips:
            print(lpips_note)
        return run_headless_verification(engine, args.verify_image)

    app = build_app(engine)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        theme=gr.themes.Soft(),
        css=".gradio-container { max-width: 1400px !important; }",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
