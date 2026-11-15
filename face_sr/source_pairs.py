"""Generate deterministic LR/HR tensors from source JPEGs during training."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


class FaceSourcePairs(Dataset):
    def __init__(self, manifest: str | Path, sources: str | Path,
                 image_root: str | Path, split: str = "train"):
        if split not in {"train", "val"}:
            raise ValueError("Source pairs are restricted to train/val")
        self.image_root = Path(image_root)
        manifest = Path(manifest)
        source_meta = json.loads(Path(sources).read_text(encoding="utf-8"))
        manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if source_meta["combined_manifest_sha256"] != manifest_sha:
            raise ValueError("Manifest checksum differs from sources.json")
        with manifest.open(newline="", encoding="utf-8") as stream:
            self.rows = [row for row in csv.DictReader(stream)
                         if row["split"] == split and row["source"] == "celebamask_hq"]
        if not self.rows:
            raise ValueError(f"No {split} CelebAMask-HQ images")
        for row in self.rows:
            relative = Path(row["relative_hr_path"])
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError(f"Unsafe source path: {relative}")
        self.manifest_sha256 = manifest_sha

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        source = self.image_root / row["relative_hr_path"]
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        if image.width != image.height or image.width < 512:
            raise ValueError(f"Expected square source at least 512px: {source}")
        hr = image.resize((512, 512), Image.Resampling.BICUBIC)
        lr = hr.resize((128, 128), Image.Resampling.BICUBIC)
        tensors = {}
        for name, picture in (("hr", hr), ("lr", lr)):
            array = np.asarray(picture, dtype=np.float32).copy()
            tensors[name] = torch.from_numpy(array.transpose(2, 0, 1)) / 127.5 - 1.0
        return {**tensors, "id": f'{row["source"]}:{row["image_id"]}'}
