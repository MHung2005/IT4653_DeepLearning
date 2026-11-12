"""Freeze model-independent validation IDs before running experiments."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def choose_validation_ids(manifest: Path, count: int, seed: int) -> dict:
    if count <= 0:
        raise ValueError("count must be positive")
    checksum = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"source", "image_id", "split"}.issubset(reader.fieldnames):
            raise ValueError("Expected source, image_id and split columns")
        candidates = [f'{row["source"]}:{row["image_id"]}' for row in reader if row["split"] == "val"]
    if len(candidates) != len(set(candidates)):
        raise ValueError("Duplicate validation IDs")
    if count > len(candidates):
        raise ValueError(f"Requested {count} IDs but only {len(candidates)} validation rows exist")
    ranked = sorted(
        candidates,
        key=lambda key: hashlib.sha256(f"{checksum}:{seed}:{key}".encode()).hexdigest(),
    )
    return {
        "manifest_sha256": checksum,
        "seed": seed,
        "split": "val",
        "selection": "lowest_sha256_rank",
        "count": count,
        "ids": ranked[:count],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/benchmarks/val_256.json"))
    args = parser.parse_args()
    benchmark = choose_validation_ids(args.manifest, args.count, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Benchmark already exists: {args.output}")
    args.output.write_text(json.dumps(benchmark, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f'Frozen {benchmark["count"]} validation IDs in {args.output}')
    print(f'Manifest SHA-256: {benchmark["manifest_sha256"]}')


if __name__ == "__main__":
    main()
