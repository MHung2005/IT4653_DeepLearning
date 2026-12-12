"""Recreate the two demo images from a local copy of the CC0 original."""

import argparse
import hashlib
from pathlib import Path

from PIL import Image
import torchvision.transforms.functional as TF

from face_sr.data.degrade import track_a_degrade


SOURCE_SHA256 = "41c64fe9d810f153e1bce58e3cbafc293e0b9ffa96880e37d1158659f0bae68c"
OUT = Path(__file__).resolve().parent / "examples"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original Bodor portre.jpg from Wikimedia Commons")
    source_path = parser.parse_args().source
    actual = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError(f"CC0 source checksum mismatch: {actual}")
    with Image.open(source_path) as source:
        hr = source.convert("RGB").crop((497, 0, 1009, 512)).resize(
            (256, 256), Image.Resampling.LANCZOS
        )
    lr = track_a_degrade(TF.to_tensor(hr), lr_size=64)
    OUT.mkdir(parents=True, exist_ok=True)
    hr.save(OUT / "bodor_hr256.png", optimize=True)
    TF.to_pil_image(lr).save(OUT / "bodor_lr64_track_a.png", optimize=True)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
