"""Load only the requested split from an immutable paired-image manifest."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class FacePairs(Dataset):
    def __init__(self, root: str | Path, split: str):
        self.root = Path(root)
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split}")
        recipe = json.loads((self.root / "recipe.json").read_text(encoding="utf-8"))
        if recipe["lr_size"] != 128 or recipe["hr_size"] != 512:
            raise ValueError("Expected the frozen 128→512 pair recipe")
        with (self.root / "pairs.csv").open(newline="", encoding="utf-8") as stream:
            self.rows = [r for r in csv.DictReader(stream) if r["split"] == split]
        if not self.rows:
            raise ValueError(f"No {split} pairs in {self.root}")
        for row in self.rows:
            for key in ("lr_path", "hr_path"):
                relative = Path(row[key])
                if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != split:
                    raise ValueError(f"Unsafe or mismatched {key}: {relative}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        images = {}
        for key, size in (("lr", 128), ("hr", 512)):
            with Image.open(self.root / row[f"{key}_path"]) as opened:
                if opened.size != (size, size):
                    raise ValueError(f"Wrong {key} shape: {row[f'{key}_path']}")
                array = np.asarray(opened.convert("RGB"), dtype=np.float32).copy()
            images[key] = torch.from_numpy(array.transpose(2, 0, 1)) / 127.5 - 1.0
        return {**images, "id": f'{row["source"]}:{row["image_id"]}'}
