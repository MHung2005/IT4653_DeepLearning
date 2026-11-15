"""Compare paired validation results using identical IDs and bootstrap intervals."""

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path


BASE_METRICS = ("psnr_rgb", "ssim_rgb")
OPTIONAL_METRICS = ("lpips",)


def read_scores(path: Path) -> dict[str, dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = set(reader.fieldnames or ())
        missing = [key for key in BASE_METRICS if key not in fieldnames]
        if missing:
            raise ValueError(f"Missing required metrics {missing} in {path}")
        metrics = BASE_METRICS + tuple(key for key in OPTIONAL_METRICS if key in fieldnames)
        rows = list(reader)
    ids = [row["id"] for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Empty or duplicate IDs in {path}")
    scores = {row["id"]: {key: float(row[key]) for key in metrics} for row in rows}
    for image_id, row_metrics in scores.items():
        for key, value in row_metrics.items():
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {key} for {image_id} in {path}")
    return scores


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def compare(files: dict[str, Path], *, repeats: int = 2000, seed: int = 42) -> dict:
    if repeats < 100:
        raise ValueError("Use at least 100 bootstrap repeats")
    scores = {name: read_scores(path) for name, path in files.items()}
    baseline = scores.get("bicubic")
    if baseline is None:
        raise ValueError("A bicubic CSV is required")
    ids = list(baseline)
    if any(set(data) != set(ids) for data in scores.values()):
        raise ValueError("Methods were evaluated on different IDs")
    metrics = BASE_METRICS + tuple(
        key for key in OPTIONAL_METRICS
        if all(key in next(iter(data.values())) for data in scores.values())
    )
    rng = random.Random(seed)
    output = {"count": len(ids), "bootstrap_repeats": repeats, "seed": seed,
              "metrics": list(metrics), "methods": {}}
    for name, data in scores.items():
        result = {}
        for key in metrics:
            values = [data[image_id][key] for image_id in ids]
            result[f"{key}_mean"] = statistics.mean(values)
            if name != "bicubic":
                differences = [data[image_id][key] - baseline[image_id][key]
                               for image_id in ids]
                boot = [statistics.mean(differences[rng.randrange(len(ids))]
                                        for _ in ids) for _ in range(repeats)]
                result[f"{key}_delta_vs_bicubic"] = statistics.mean(differences)
                result[f"{key}_delta_ci95"] = [percentile(boot, 0.025),
                                                percentile(boot, 0.975)]
        output["methods"][name] = result
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bicubic", type=Path, required=True)
    parser.add_argument("--sparnet", type=Path)
    parser.add_argument("--hifacegan", type=Path)
    parser.add_argument("--psfrgan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    files = {name: path for name in ("bicubic", "sparnet", "hifacegan", "psfrgan")
             if (path := getattr(args, name)) is not None}
    result = compare(files, repeats=args.repeats, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
