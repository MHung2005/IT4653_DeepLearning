"""Load deterministic LR/HR pairs together with CelebAMask-HQ label maps."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MaskedFaceSourcePairs(Dataset):
    def __init__(self, manifest: str | Path, sources: str | Path,
                 image_root: str | Path, masks_root: str | Path,
                 split: str = "train"):
        if split not in {"train", "val"}:
            raise ValueError("Masked source pairs are restricted to train/val")
        self.image_root = Path(image_root)
        self.masks_root = Path(masks_root)
        manifest = Path(manifest)
        source_meta = json.loads(Path(sources).read_text(encoding="utf-8"))
        manifest_sha = file_sha(manifest)
        if source_meta["combined_manifest_sha256"] != manifest_sha:
            raise ValueError("Manifest checksum differs from sources.json")
        mask_recipe = json.loads((self.masks_root / "recipe.json").read_text(encoding="utf-8"))
        if mask_recipe["source_manifest_sha256"] != manifest_sha:
            raise ValueError("Mask recipe was built from a different source manifest")
        masks_csv = self.masks_root / "masks.csv"
        if mask_recipe["mask_manifest_sha256"] != file_sha(masks_csv):
            raise ValueError("Mask manifest checksum differs from recipe.json")
        with masks_csv.open(newline="", encoding="utf-8") as stream:
            masks = {row["image_id"]: row for row in csv.DictReader(stream)
                     if row["split"] == split}
        with manifest.open(newline="", encoding="utf-8") as stream:
            self.rows = [row for row in csv.DictReader(stream)
                         if row["split"] == split and row["source"] == "celebamask_hq"]
        if not self.rows or len(masks) != len(self.rows):
            raise ValueError(f"Image/mask count differs for {split}")
        for row in self.rows:
            mask = masks.get(row["image_id"])
            if mask is None:
                raise ValueError(f"Missing mask for image {row['image_id']}")
            row["mask_path"] = mask["mask_path"]
        self.manifest_sha256 = manifest_sha
        self.mask_manifest_sha256 = mask_recipe["mask_manifest_sha256"]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        with Image.open(self.image_root / row["relative_hr_path"]) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        hr = image.resize((512, 512), Image.Resampling.BICUBIC)
        lr = hr.resize((128, 128), Image.Resampling.BICUBIC)
        tensors = {}
        for name, picture in (("hr", hr), ("lr", lr)):
            array = np.asarray(picture, dtype=np.float32).copy()
            tensors[name] = torch.from_numpy(array.transpose(2, 0, 1)) / 127.5 - 1.0
        with Image.open(self.masks_root / row["mask_path"]) as opened:
            mask = np.asarray(opened.convert("L"), dtype=np.uint8).copy()
        if mask.shape != (512, 512) or int(mask.max()) > 18:
            raise ValueError(f"Invalid label map for image {row['image_id']}")
        return {**tensors, "mask": torch.from_numpy(mask).long(),
                "id": f'celebamask_hq:{row["image_id"]}'}
