"""Load trained checkpoints and fixed validation examples for layer inspection.

A missing checkpoint is an error: inspection of randomly initialised weights is
never produced silently.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from face_sr.data.degrade import bicubic_upsample, load_hr_image, track_a_degrade
from face_sr.inference import select_checkpoint_weights
from face_sr.models.registry import build_model, count_trainable_parameters

RUNS_DIR_ENV = "FACE_SR_RUNS_DIR"

# Default checkpoint locations (relative to the runs directory) and weight mode.
DEFAULT_CHECKPOINTS: Dict[str, Dict[str, str]] = {
    "residual_small": {"path": "final_baseline/best.pt", "weights": "raw", "title": "ResidualSmall 30k"},
    "face_attn_sr": {"path": "final_attention/best.pt", "weights": "raw", "title": "FaceAttnSR 30k"},
    "face_swinir": {"path": "phase_e3_30k/best.pt", "weights": "ema", "title": "SwinIR 30k (EMA)"},
    "face_res_unet": {"path": "face_res_unet/best.pt", "weights": "auto", "title": "FaceResUNet"},
}


def find_project_root(start: Optional[Path] = None) -> Path:
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "face_sr").is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate the Face-SR project root from {here}")


def runs_dir(project_root: Path) -> Path:
    override = os.environ.get(RUNS_DIR_ENV)
    return Path(override) if override else project_root / "runs"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class LoadedModel:
    key: str
    title: str
    model: nn.Module
    config: Dict[str, Any]
    weights: str
    step: Optional[int]
    path: Path
    sha256: str
    num_params: int

    def describe(self) -> str:
        return (
            f"{self.title}: model.name={self.config['model']['name']}, weights={self.weights}, "
            f"step={self.step}, params={self.num_params:,}, sha256={self.sha256[:16]}..., path={self.path}"
        )


def load_trained_model(key: str, project_root: Path, device: torch.device, path: Optional[Path] = None) -> LoadedModel:
    """Build the exact architecture from the checkpoint config and load weights strictly."""
    spec = DEFAULT_CHECKPOINTS[key]
    ckpt_path = Path(path) if path is not None else runs_dir(project_root) / spec["path"]
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint for '{key}' not found: {ckpt_path}\n"
            f"Copy the trained checkpoint there (or set {RUNS_DIR_ENV} to the folder that contains "
            f"'{spec['path']}'). Layer inspection refuses to run on randomly initialised weights."
        )

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config")
    if not config or "model" not in config:
        raise ValueError(f"Checkpoint {ckpt_path} has no stored config; cannot rebuild the exact architecture.")
    if config["model"].get("name") != key:
        raise ValueError(f"Checkpoint {ckpt_path} is model '{config['model'].get('name')}', expected '{key}'.")

    model = build_model(config)
    state, selected = select_checkpoint_weights(checkpoint, spec["weights"])
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return LoadedModel(
        key=key,
        title=spec["title"],
        model=model,
        config=config,
        weights=selected,
        step=checkpoint.get("step"),
        path=ckpt_path,
        sha256=sha256_file(ckpt_path),
        num_params=count_trainable_parameters(model),
    )


@dataclass
class Example:
    image_id: str
    hr: torch.Tensor  # (3, 256, 256) in [0, 1]
    lr: torch.Tensor  # (3, 64, 64) in [0, 1], Track A
    bicubic: torch.Tensor  # (3, 256, 256) in [0, 1]


def load_val_examples(
    project_root: Path,
    num_images: int,
    seed: int = 42,
    images_root: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    split: str = "val",
) -> List[Example]:
    """Deterministic sample of real images from the official split, degraded with Track A."""
    import pandas as pd

    manifest_path = manifest_path or project_root / "data" / "splits" / "manifest.csv"
    images_root = images_root or project_root / "data" / "CelebAMask-HQ" / "CelebA-HQ-img"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path} (run tools/prepare_manifest.py)")
    if not images_root.is_dir():
        raise FileNotFoundError(f"Images root not found: {images_root}")

    df = pd.read_csv(manifest_path, dtype=str)
    df = df[df["split"] == split].sort_values("image_id", key=lambda s: s.astype(int))
    rows = df.sample(n=min(num_images, len(df)), random_state=seed)

    examples = []
    for _, row in rows.iterrows():
        hr = load_hr_image(str(images_root / row["relative_hr_path"]), target_size=256)
        lr = track_a_degrade(hr, lr_size=64)
        examples.append(Example(row["image_id"], hr, lr, bicubic_upsample(lr, hr_size=256)))
    return examples
