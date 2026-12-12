"""Package tracked source, with optional frozen demo weights, into local ZIP files."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = (
    Path("runs/final_baseline/best.pt"),
    Path("runs/phase_e3_30k/best.pt"),
    Path("runs/phase_e4_finetune_5k/checkpoint_step_5000.pt"),
)
EXPECTED_WEIGHT_SHA256 = {
    "runs/phase_e3_30k/best.pt": "40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323",
    "runs/phase_e4_finetune_5k/checkpoint_step_5000.pt": "7b8ef3632ffc71337b7bd7c5763b41d32c970703af7968d039fb0bc1ab3a08da",
}


def git_output(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tracked_files() -> list[Path]:
    paths = [Path(raw.decode("utf-8")) for raw in git_output("ls-files", "-z").split(b"\0") if raw]
    if not paths or any(path.is_absolute() or ".." in path.parts for path in paths):
        raise ValueError("Invalid tracked file paths from Git.")
    return sorted(path for path in paths if path.parts[0] != "runs")


def package(with_weights: bool, out_dir: Path) -> Path:
    if git_output("status", "--porcelain"):
        raise RuntimeError("Commit or discard worktree changes before packaging.")
    commit = git_output("rev-parse", "--short=12", "HEAD").decode().strip()
    kind = "demo" if with_weights else "source"
    files = tracked_files() + (list(WEIGHTS) if with_weights else [])
    entries = []
    for relative in files:
        path = ROOT / relative
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"Missing or unsupported package file: {relative}")
        checksum = sha256_file(path)
        expected = EXPECTED_WEIGHT_SHA256.get(relative.as_posix())
        if expected is not None and checksum != expected:
            raise ValueError(f"Frozen checkpoint checksum mismatch: {relative}")
        entries.append({"path": relative.as_posix(), "bytes": path.stat().st_size, "sha256": checksum})
    manifest = {
        "format": 1,
        "kind": kind,
        "git_commit": commit,
        "root_folder": "face_sr",
        "training_or_evaluation_datasets_included": False,
        "cc0_report_illustration_included": False,
        "cc0_demo_examples_included": True,
        "files": entries,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"face_sr_{kind}_{commit}.zip"
    partial = archive.with_suffix(".zip.partial")
    try:
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
            for relative in files:
                with (ROOT / relative).open("rb") as source, bundle.open(
                    f"face_sr/{relative.as_posix()}", "w"
                ) as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
            bundle.writestr(
                "face_sr/PACKAGE_MANIFEST.json",
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            )
        with zipfile.ZipFile(partial) as bundle:
            bad_file = bundle.testzip()
            if bad_file is not None:
                raise ValueError(f"ZIP CRC failed: {bad_file}")
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Created {archive} ({archive.stat().st_size / (1024 * 1024):.1f} MiB; {len(entries)} files)")
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-weights", action="store_true", help="Include the three frozen demo checkpoints")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "submission")
    args = parser.parse_args()
    package(args.with_weights, args.out_dir)


if __name__ == "__main__":
    main()
