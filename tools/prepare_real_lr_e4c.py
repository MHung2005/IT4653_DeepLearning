"""Recreate the frozen native-pixel LR evaluation crops outside Git."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(
    manifest_path: Path, output_dir: Path, offline: bool = False,
    source_dir: Path | None = None,
) -> None:
    manifest = json.loads(manifest_path.read_text())
    crop_size = manifest.get("crop_size", 64)
    sources = source_dir or output_dir / "sources"
    crops = output_dir / "crops"
    sources.mkdir(parents=True, exist_ok=True)
    crops.mkdir(parents=True, exist_ok=True)

    for item in manifest["items"]:
        source = sources / item["source_file"]
        if not source.exists():
            if offline:
                raise FileNotFoundError(source)
            url = item["source_url"].replace("/blob/main/", "/resolve/main/")
            request = Request(url, headers={"User-Agent": "FaceSRResearch/0.1"})
            partial = source.with_suffix(".download")
            with urlopen(request, timeout=60) as response, partial.open("wb") as stream:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(chunk)
            if sha256_file(partial) != item["source_sha256"]:
                partial.unlink()
                raise ValueError(f"Downloaded source checksum mismatch: {source}")
            partial.replace(source)
        if sha256_file(source) != item["source_sha256"]:
            raise ValueError(f"Source checksum mismatch: {source}")
        with Image.open(source) as image:
            if list(image.size) != item["source_dimensions"]:
                raise ValueError(f"Source dimensions changed: {source}")
            box = item["crop_xyxy"]
            if box[2] - box[0] != crop_size or box[3] - box[1] != crop_size:
                raise ValueError(f"Expected native {crop_size}×{crop_size} crop: {item['id']}")
            crop = image.convert("RGB").crop(tuple(box))
            if hashlib.sha256(crop.tobytes()).hexdigest() != item["crop_rgb_sha256"]:
                raise ValueError(f"Native LR pixel checksum mismatch: {item['id']}")
            crop_path = crops / f"{item['id']}.png"
            crop.save(crop_path)
    print(f"Prepared {len(manifest['items'])} native LR crops in {crops}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("tools/real_lr_e4c_manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/real_lr_e4c"))
    parser.add_argument("--source-dir", type=Path, help="Reuse already downloaded source images")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.manifest, args.out_dir, args.offline, args.source_dir)


if __name__ == "__main__":
    main()
