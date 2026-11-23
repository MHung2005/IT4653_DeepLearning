"""Bundle experiment code and manifests for a Kaggle notebook, without face images."""

import argparse
import json
import zipfile
from pathlib import Path


# The complete face_sr package is bundled, including the vendored model code in
# face_sr/models.  Keep this list for the experiment drivers.
TOOL_FILES = (
    "tools/build_pairs.py", "tools/build_face_masks.py", "tools/build_track_b_pairs.py",
    "tools/b1_calibration_and_profile.py", "tools/b1_fpn_diagnostic.py",
    "tools/b2_zero_shot_val.py", "tools/b3_train.py", "tools/b4_final_test_eval.py",
    "tools/train_sparnet.py", "tools/train_reconstruction.py",
    "tools/train_psfr_parse.py",
    "tools/evaluate.py", "tools/compare_results.py", "tools/make_comparison_grid.py",
)
DATA_FILES = (
    "benchmarks/celebahq_val_256.json",
    "benchmarks/celebahq_test_2824.json",
    "benchmarks/celebahq_test_vis_12.json",
    "data/manifest.csv", "data/sources.json",
)
LICENSE_FILES = (
    "face_sr/models/hifacegan/LICENSE",
    "face_sr/models/sparnet/LICENSE",
    "face_sr/models/psfrgan/LICENSE",
)


def _code_files(project: Path) -> list[str]:
    return sorted(
        path.relative_to(project).as_posix()
        for path in (project / "face_sr").rglob("*.py")
    )


def package(project: Path, output: Path) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    names = _code_files(project) + list(TOOL_FILES) + list(DATA_FILES) + list(LICENSE_FILES)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            source = project / name
            if not source.is_file():
                raise FileNotFoundError(source)
            archive.write(source, arcname=name)
    return {"archive": str(output), "files": len(names), "bytes": output.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("artifacts/face_sr_code.zip"))
    print(json.dumps(package(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
