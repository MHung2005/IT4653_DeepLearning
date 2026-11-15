"""Combine CelebAMask-HQ component PNGs into deterministic 19-class label maps."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image


LABELS = (
    "skin", "nose", "eye_g", "l_eye", "r_eye", "l_brow", "r_brow",
    "l_ear", "r_ear", "mouth", "u_lip", "l_lip", "hair", "hat",
    "ear_r", "neck_l", "neck", "cloth",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_one(row: dict[str, str], *, annotations: Path, output: Path) -> dict[str, str]:
    image_id = row["image_id"]
    if not image_id.isdecimal() or not 0 <= int(image_id) < 30_000:
        raise ValueError(f"Invalid CelebAMask-HQ image ID: {image_id}")
    split = row["split"]
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split: {split}")
    numeric_id = int(image_id)
    folder = annotations / str(numeric_id // 2000)
    label_map = np.zeros((512, 512), dtype=np.uint8)
    components = 0
    for label_index, label in enumerate(LABELS, start=1):
        component = folder / f"{numeric_id:05d}_{label}.png"
        if not component.is_file():
            continue
        with Image.open(component) as opened:
            array = np.asarray(opened.convert("L"))
        if array.shape != (512, 512):
            raise ValueError(f"Wrong component shape {array.shape}: {component}")
        label_map[array != 0] = label_index
        components += 1
    if components == 0:
        raise FileNotFoundError(f"No component masks for image {image_id}")
    relative = Path(split) / f"{numeric_id}.png"
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(label_map, mode="L").save(destination, compress_level=6)
    return {
        "source": "celebamask_hq", "image_id": image_id, "split": split,
        "mask_path": relative.as_posix(), "components": str(components),
        "mask_sha256": sha256(destination),
    }


def build(manifest: Path, annotations: Path, output: Path, workers: int = 4) -> dict:
    if workers < 1:
        raise ValueError("workers must be positive")
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["source"] == "celebamask_hq"]
    if len(rows) != 30_000:
        raise ValueError(f"Expected 30,000 CelebAMask-HQ rows, found {len(rows)}")
    output.mkdir(parents=True, exist_ok=True)
    worker = partial(build_one, annotations=annotations, output=output)
    if workers == 1:
        results = [worker(row) for row in rows]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(worker, rows, chunksize=16))
    results.sort(key=lambda row: int(row["image_id"]))
    mask_manifest = output / "masks.csv"
    fields = ("source", "image_id", "split", "mask_path", "components", "mask_sha256")
    with mask_manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    counts = {split: sum(row["split"] == split for row in results)
              for split in ("train", "val", "test")}
    recipe = {
        "source_manifest_sha256": sha256(manifest),
        "mask_manifest_sha256": sha256(mask_manifest),
        "size": 512,
        "labels": {"0": "background", **{str(i): name for i, name in enumerate(LABELS, 1)}},
        "overlap_rule": "later_labels_overwrite_earlier_labels",
        "counts": counts,
    }
    (output / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    return {"masks": len(results), "counts": counts,
            "mask_manifest_sha256": recipe["mask_manifest_sha256"],
            "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
