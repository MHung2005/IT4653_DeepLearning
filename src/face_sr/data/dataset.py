"""Dataset implementation for Face SR."""

import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import torch
from torch.utils.data import Dataset

from face_sr.data.degrade import apply_train_augmentation, load_hr_image, sparnethd_style_degrade, track_a_degrade
from face_sr.data.fixtures import get_all_fixture_images
from face_sr.data.manifest import ManifestRow, load_manifest


class FaceSRDataset(Dataset):
    """Face Super-Resolution dataset supporting real manifests and in-memory synthetic fixtures."""

    def __init__(
        self,
        images_root: Optional[str | Path] = None,
        manifest_path: Optional[str | Path] = None,
        split: str = "train",
        augment_horizontal_flip: bool = True,
        synthetic: bool = False,
        synthetic_num_images: int = 8,
        synthetic_split: bool = False,
        hr_size: int = 256,
        lr_size: int = 64,
        train_degradation: str = "track_a",
        track_a_probability: float = 0.2,
        sparnet_hd_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.images_root = Path(images_root) if images_root else None
        self.split = split
        self.augment = augment_horizontal_flip if split == "train" else False
        self.synthetic = synthetic
        self.hr_size = hr_size
        self.lr_size = lr_size
        if train_degradation not in ("track_a", "sparnet_hd"):
            raise ValueError(f"Unknown training degradation: {train_degradation}")
        if not 0.0 <= track_a_probability <= 1.0:
            raise ValueError("track_a_probability must be in [0, 1]")
        self.train_degradation = train_degradation if split == "train" else "track_a"
        self.track_a_probability = track_a_probability
        self.sparnet_hd_config = sparnet_hd_config

        if synthetic:
            fixtures = get_all_fixture_images(size=hr_size)[:synthetic_num_images]
            if synthetic_split:
                n_train = max(1, int(len(fixtures) * 0.75))
                if split == "train":
                    selected = fixtures[:n_train]
                elif split == "val":
                    selected = fixtures[n_train:]
                else:
                    selected = fixtures[n_train:]
                self.samples = [(name, tensor) for name, tensor in selected]
            else:
                self.samples = [(name, tensor) for name, tensor in fixtures]
        else:
            assert manifest_path is not None, "manifest_path must be provided when synthetic=False"
            assert self.images_root is not None, "images_root must be provided when synthetic=False"
            all_rows = load_manifest(manifest_path)
            self.samples = [r for r in all_rows if r.split == split]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.synthetic:
            image_id, hr = self.samples[idx]
            # Copy tensor to avoid modifying cached fixture
            hr = hr.clone()
        else:
            row: ManifestRow = self.samples[idx]
            image_id = row.image_id
            full_path = self.images_root / row.relative_hr_path
            hr = load_hr_image(str(full_path), target_size=self.hr_size)

        if self.augment:
            hr = apply_train_augmentation(hr, p_flip=0.5)

        if self.train_degradation == "sparnet_hd" and random.random() >= self.track_a_probability:
            lr = sparnethd_style_degrade(hr, lr_size=self.lr_size, config=self.sparnet_hd_config)
        else:
            lr = track_a_degrade(hr, lr_size=self.lr_size)

        res = {
            "image_id": image_id,
            "lr": lr.float(),
            "hr": hr.float(),
        }
        return res
