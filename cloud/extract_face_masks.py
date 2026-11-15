"""Extract and verify the audited CelebAMask-HQ label-map archive on Modal."""

import modal


app = modal.App("deep-face-sr-extract-masks")
volume = modal.Volume.from_name("face-sr-data-v2")
EXPECTED_MANIFEST_SHA256 = "6f8c10acc8ff77857d52b1bffe8e4a42d48a4f1d7f2442d068b29d2967e486f7"


@app.function(cpu=4, memory=4096, timeout=1800, volumes={"/data": volume})
def extract_masks() -> dict:
    import hashlib
    import tarfile
    from pathlib import Path

    archive_path = Path("/data/CelebAMask-HQ/labels512.tar")
    destination = Path("/data/CelebAMask-HQ/labels512")
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive member: {member.name}")
        archive.extractall(destination, filter="data")
    png_count = sum(1 for _ in destination.rglob("*.png"))
    if png_count != 30_000:
        raise ValueError(f"Expected 30,000 label maps, found {png_count}")
    digest = hashlib.sha256((destination / "masks.csv").read_bytes()).hexdigest()
    if digest != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"Mask manifest checksum differs: {digest}")
    volume.commit()
    return {"destination": str(destination), "png_count": png_count,
            "mask_manifest_sha256": digest}


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(extract_masks.remote(), indent=2))
