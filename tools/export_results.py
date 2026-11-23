"""Copy the small experiment outputs into a tracked results/ snapshot.

The full experiment outputs, including large image pairs and checkpoints, stay in
runs/ or on the Modal volume.  This snapshot contains the small JSON reports, CSV
summaries and validation logs needed to see what was produced and reproduce the
final metrics.  Run it after experiments change:

    python -m tools.export_results
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import json

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 2_000_000

EXPORT_PATTERNS = (
    "bicubic_val256.json",
    "bicubic_val256.csv",
    "sparnet_step25000_val256.csv",
    "hifacegan_step10000_val256.csv",
    "hifacegan_stable_run_info.json",
    "hifacegan_stable_comparison_step10000.json",
    "modal_run_info_step25000.json",
    "modal_comparison_step25000.json",
    "final_test_2824_v1/*.json",
    "final_test_2824_v1/*.csv",
    "psfrgan_gate_v1/*.json",
    "track_b_b1_v1/reports/**/*.json",
    "track_b_b1_v1/reports/**/*.txt",
    "track_b_b1_v1/reports_b1_1/**/*.json",
    "track_b_b1_v1/reports_b1_2/**/*.json",
    "track_b_b1_v1/manifests/*.json",
    "track_b_b2_v1/reports/**/*.json",
    "track_b_b2_v1/reports/**/*.txt",
    "track_b_b2_v1/candidate_registry.json",
    "track_b_b2_v1/visuals/*.json",
    "track_b_b3_v1/reports/**/*.json",
    "track_b_b3_v1/*/training_summary.json",
    "track_b_b3_v1/*/candidate_registry_*.json",
    "track_b_b3_v1/*/val_step_*.json",
    "track_b_b3_v1/candidate_registry.json",
    "track_b_b4_v1/reports/**/*.json",
    "track_b_b4_v1/*/b4_test_*.json",
    "track_b_b4_v1/*/test_*.csv",
    "track_b_hifacegan_bn_diag_v1/*.json",
    "track_b_hifacegan_bn_modes_v1/*.json",
)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(root: Path) -> dict:
    runs = root / "runs"
    results = root / "results"
    copied: dict[str, dict] = {}
    for pattern in EXPORT_PATTERNS:
        for src in sorted(runs.glob(pattern)):
            if not src.is_file():
                continue
            size = src.stat().st_size
            if size > MAX_BYTES:
                continue
            rel = src.relative_to(runs)
            dst = results / rel
            if dst.exists() and dst.stat().st_size != size:
                dst.unlink()
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
            lines = dst.read_text(encoding="utf-8").splitlines()
            cleaned = "\n".join(line.rstrip() for line in lines) + "\n"
            if dst.read_text(encoding="utf-8") != cleaned:
                dst.write_text(cleaned, encoding="utf-8")
            copied[str(rel)] = {
                "source": f"runs/{rel}",
                "bytes": size,
                "sha256": _sha256(dst),
            }
    manifest = {
        "version": 1,
        "source_root": "runs",
        "results_root": "results",
        "count": len(copied),
        "total_bytes": sum(entry["bytes"] for entry in copied.values()),
        "files": [copied[key] for key in sorted(copied)],
    }
    manifest_path = results / "MANIFEST.json"
    results.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    manifest = export(args.root)
    print(f"Exported {manifest['count']} files ({manifest['total_bytes']} bytes) to results/")


if __name__ == "__main__":
    main()
