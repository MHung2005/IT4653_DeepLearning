"""On-the-fly deterministic Track B dataset and epoch-bound resume wrapper."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from face_sr.degradation import (
    HR_SIZE,
    degrade_hr512_to_lr128_uint8,
    to_model_tensor_11,
)


def epoch_permutation(num_samples: int, epoch: int, perm_seed_base: int = 2026) -> list[int]:
    """Return deterministic sample order using PyTorch Generator seed = 2026 + epoch."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    generator = torch.Generator().manual_seed(int(perm_seed_base) + int(epoch))
    return torch.randperm(num_samples, generator=generator).tolist()


class TrackBSourcePairs(Dataset):
    """On-the-fly Track B dataset keyed by deterministic (base_seed, epoch, image_id)."""

    def __init__(
        self,
        manifest: str | Path,
        sources: str | Path,
        image_root: str | Path,
        split: str = "train",
        base_seed: int = 202611,
        forced_tier: str | None = None,
        epoch: int = 0,
    ):
        if split not in {"train", "val"}:
            raise ValueError("On-the-fly Track B pairs are restricted to train/val")
        self.image_root = Path(image_root)
        manifest = Path(manifest)
        source_meta = json.loads(Path(sources).read_text(encoding="utf-8"))
        manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if source_meta["combined_manifest_sha256"] != manifest_sha:
            raise ValueError("Manifest checksum differs from sources.json")
        with manifest.open(newline="", encoding="utf-8") as stream:
            self.rows = [
                row
                for row in csv.DictReader(stream)
                if row["split"] == split and row["source"] == "celebamask_hq"
            ]
        if not self.rows:
            raise ValueError(f"No {split} CelebAMask-HQ images")
        for row in self.rows:
            relative = Path(row["relative_hr_path"])
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError(f"Unsafe source path: {relative}")
        self.manifest_sha256 = manifest_sha
        self.base_seed = int(base_seed)
        self.forced_tier = forced_tier
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def get_sample(self, index: int, epoch: int | None = None) -> dict:
        row = self.rows[index]
        canonical_id = f'{row["source"]}:{row["image_id"]}'
        use_epoch = self.epoch if epoch is None else int(epoch)
        source = self.image_root / row["relative_hr_path"]
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        if image.width != image.height or image.width < HR_SIZE:
            raise ValueError(f"Expected square source at least {HR_SIZE}px: {source}")
        hr = image.resize((HR_SIZE, HR_SIZE), Image.Resampling.BICUBIC)
        lr_img, tier = degrade_hr512_to_lr128_uint8(
            hr,
            base_seed=self.base_seed,
            epoch=use_epoch,
            image_id=canonical_id,
            forced_tier=self.forced_tier,
        )
        return {
            "lr": to_model_tensor_11(lr_img),
            "hr": to_model_tensor_11(hr),
            "id": canonical_id,
            "tier": tier,
            "epoch": use_epoch,
        }

    def __getitem__(self, index: int) -> dict:
        return self.get_sample(index, epoch=self.epoch)


class EpochTrackBDataset(Dataset):
    """Immutable epoch-bound view over TrackBSourcePairs safe across DataLoader workers."""

    def __init__(self, base: TrackBSourcePairs, epoch: int):
        self.base = base
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        return self.base.get_sample(index, epoch=self.epoch)
