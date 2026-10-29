"""Inspect dataset splits, shapes, and value ranges."""

import argparse
from pathlib import Path
import torch
from face_sr.config import load_config
from face_sr.data.dataset import FaceSRDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect dataset samples")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to config file")
    parser.add_argument("--n", type=int, default=8, help="Number of samples to inspect")
    parser.add_argument("--split", type=str, default="train", help="Split to inspect")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic mode")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    use_synthetic = args.synthetic or (cfg["data"]["images_root"] is None)
    if use_synthetic:
        print("[INFO] Real images_root not configured; inspecting deterministic synthetic fixtures.")
        dataset = FaceSRDataset(
            synthetic=True,
            synthetic_num_images=args.n,
            split=args.split,
        )
    else:
        manifest_path = Path(cfg["data"]["manifests_root"]) / "manifest.csv"
        dataset = FaceSRDataset(
            images_root=cfg["data"]["images_root"],
            manifest_path=manifest_path,
            split=args.split,
        )

    print(f"Dataset length ({args.split}): {len(dataset)}")
    num_to_show = min(args.n, len(dataset))
    for i in range(num_to_show):
        sample = dataset[i]
        lr, hr = sample["lr"], sample["hr"]
        img_id = sample["image_id"]
        print(
            f"Sample {i:02d} [{img_id}]: LR shape={tuple(lr.shape)} range=[{lr.min():.3f}, {lr.max():.3f}], "
            f"HR shape={tuple(hr.shape)} range=[{hr.min():.3f}, {hr.max():.3f}]"
        )
        assert lr.shape == (3, 64, 64), f"Bad LR shape: {lr.shape}"
        assert hr.shape == (3, 256, 256), f"Bad HR shape: {hr.shape}"
        assert 0.0 <= lr.min() and lr.max() <= 1.0, f"LR out of [0, 1]: {lr.min()}, {lr.max()}"
        assert 0.0 <= hr.min() and hr.max() <= 1.0, f"HR out of [0, 1]: {hr.min()}, {hr.max()}"

    print("All inspected samples satisfy shape and value range contracts.")


if __name__ == "__main__":
    main()

