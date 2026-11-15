"""Bundle experiment code and manifests for a Kaggle notebook, without face images."""

import argparse
import json
import zipfile
from pathlib import Path


CODE_FILES = (
    "face_sr/__init__.py", "face_sr/pairs.py", "face_sr/source_pairs.py", "face_sr/sparnet.py",
    "face_sr/metrics.py", "face_sr/hifacegan.py", "face_sr/masked_source_pairs.py",
    "face_sr/psfrgan.py", "tools/build_pairs.py", "tools/build_face_masks.py",
    "tools/train_sparnet.py", "tools/train_reconstruction.py",
    "tools/train_psfr_parse.py",
    "tools/evaluate.py", "tools/compare_results.py", "tools/make_comparison_grid.py",
    "tools/fetch_upstreams.py",
    "benchmarks/celebahq_val_256.json",
    "benchmarks/celebahq_test_2824.json",
    "benchmarks/celebahq_test_vis_12.json",
    "data/manifest.csv", "data/sources.json",
)
UPSTREAM_FILES = ("models/sparnet.py", "models/blocks.py", "LICENSE")
HIFACE_FILES = (
    "models/networks/generator.py", "models/networks/normalization.py",
    "models/networks/architecture.py", "models/networks/base_network.py",
    "models/networks/sync_batchnorm/__init__.py",
    "models/networks/sync_batchnorm/batchnorm.py",
    "models/networks/sync_batchnorm/replicate.py",
    "models/networks/sync_batchnorm/comm.py",
    "options/config_hifacegan.py", "LICENSE",
)
PSFR_FILES = ("models/networks.py", "models/blocks.py", "models/psfrnet.py", "LICENSE")


def package(project: Path, output: Path) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in CODE_FILES:
            source = project / name
            if not source.is_file():
                raise FileNotFoundError(source)
            archive.write(source, arcname=name)
        upstream = project / "external/Face-SPARNet"
        for name in UPSTREAM_FILES:
            archive.write(upstream / name, arcname=f"external/Face-SPARNet/{name}")
        archive.writestr("external/Face-SPARNet/models/__init__.py", "")
        hiface = project / "external/Face-Renovation"
        for name in HIFACE_FILES:
            archive.write(hiface / name, arcname=f"external/Face-Renovation/{name}")
        for name in ("models/__init__.py", "models/networks/__init__.py", "data/__init__.py"):
            archive.writestr(f"external/Face-Renovation/{name}", "")
        psfr = project / "external/PSFRGAN"
        for name in PSFR_FILES:
            archive.write(psfr / name, arcname=f"external/PSFRGAN/{name}")
    return {"archive": str(output),
            "files": len(CODE_FILES) + len(UPSTREAM_FILES) + len(HIFACE_FILES) + len(PSFR_FILES) + 4,
            "bytes": output.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("artifacts/face_sr_code.zip"))
    print(json.dumps(package(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
