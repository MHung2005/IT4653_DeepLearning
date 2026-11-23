"""Build frozen Track B calibration_8 and val256/test benchmarks (Mild, Medium, Severe)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps

from face_sr.degradation import (
    HR_SIZE,
    LR_SIZE,
    check_pinned_environment,
    degrade_hr512_to_lr128_uint8,
    recipe_metadata,
    runtime_versions,
    save_offline_lr_png,
)


PAIR_FIELDS = (
    "source",
    "image_id",
    "split",
    "tier",
    "hr_path",
    "lr_path",
    "source_sha256",
    "hr_sha256",
    "lr_sha256",
)

CALIBRATION_TIERS: tuple[str, ...] = (
    "clean",
    "mild",
    "medium",
    "medium",
    "medium",
    "medium",
    "severe",
    "severe",
)
CALIBRATION_BASE_SEED = 99001
BENCHMARK_SEEDS: dict[tuple[str, str], int] = {
    ("val", "mild"): 30101,
    ("val", "medium"): 30201,
    ("val", "severe"): 30301,
    ("test", "mild"): 40101,
    ("test", "medium"): 40201,
    ("test", "severe"): 40301,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _init_worker() -> None:
    torch.set_num_threads(1)


def load_validated_manifest(
    manifest: Path, sources: Path, source_roots: list[str] | None = None
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], dict[str, Path], str]:
    manifest_sha = sha256_file(manifest)
    metadata = json.loads(sources.read_text(encoding="utf-8"))
    if metadata["combined_manifest_sha256"] != manifest_sha:
        raise ValueError("Manifest checksum differs from sources.json")
    roots = {name: Path(path) for name, path in metadata["roots"].items()}
    for override in source_roots or []:
        name, sep, path = override.partition("=")
        if not sep or name not in roots or not path:
            raise ValueError(f"Expected known_source=/absolute/path: {override}")
        roots[name] = Path(path)

    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {
            "source",
            "image_id",
            "split",
            "relative_hr_path",
        }.issubset(reader.fieldnames):
            raise ValueError("Manifest is missing required columns")
        rows = list(reader)

    by_key: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["source"] not in roots:
            raise ValueError(f"Unknown source: {row['source']}")
        relative = Path(row["relative_hr_path"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError(f"Unsafe image path: {relative}")
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {row['split']}")
        key = f"{row['source']}:{row['image_id']}"
        if key in by_key:
            raise ValueError(f"Duplicate source/image_id in manifest: {key}")
        by_key[key] = row

    return rows, by_key, roots, manifest_sha


def select_calibration_8(manifest: Path, sources: Path) -> dict[str, Any]:
    """Rank all train IDs by SHA-256('track_b_calibration:2026:<image_id>') and assign 1/1/4/2 tiers."""
    rows, _, _, manifest_sha = load_validated_manifest(manifest, sources)
    train_rows = [row for row in rows if row["split"] == "train"]
    if len(train_rows) < len(CALIBRATION_TIERS):
        raise ValueError(f"Need at least {len(CALIBRATION_TIERS)} train rows, got {len(train_rows)}")

    ranked = sorted(
        train_rows,
        key=lambda row: (
            hashlib.sha256(
                f"track_b_calibration:2026:{row['source']}:{row['image_id']}".encode("utf-8")
            ).hexdigest(),
            f"{row['source']}:{row['image_id']}",
        ),
    )
    chosen = ranked[: len(CALIBRATION_TIERS)]
    entries = []
    for idx, (row, tier) in enumerate(zip(chosen, CALIBRATION_TIERS)):
        canonical_id = f"{row['source']}:{row['image_id']}"
        hash_input = f"track_b_calibration:2026:{canonical_id}"
        entries.append(
            {
                "rank": idx,
                "canonical_id": canonical_id,
                "source": row["source"],
                "image_id": row["image_id"],
                "split": row["split"],
                "hash_input": hash_input,
                "selection_sha256": hashlib.sha256(hash_input.encode("utf-8")).hexdigest(),
                "assigned_tier": tier,
            }
        )
    return {
        "manifest_sha256": manifest_sha,
        "hash_template": "track_b_calibration:2026:<source>:<image_id>",
        "split": "train",
        "count": len(entries),
        "base_seed": CALIBRATION_BASE_SEED,
        "epoch": 0,
        "tier_allocation": {"clean": 1, "mild": 1, "medium": 4, "severe": 2},
        "ids": [e["canonical_id"] for e in entries],
        "entries": entries,
    }


def _build_one_pair(task: tuple[dict[str, str], str, str, int, int, str, dict | None]) -> dict[str, str]:
    row, root, output_dir, base_seed, epoch, forced_tier, previous = task
    source_path = Path(root) / row["relative_hr_path"]
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    canonical_id = f"{row['source']}:{row['image_id']}"
    stem = f"{row['source']}__{row['image_id']}"
    hr_rel = Path(row["split"]) / "hr" / f"{stem}.png"
    lr_rel = Path(row["split"]) / "lr" / f"{stem}.png"
    out_root = Path(output_dir)
    hr_path = out_root / hr_rel
    lr_path = out_root / lr_rel
    source_sha = sha256_file(source_path)

    previous_valid = bool(
        previous
        and previous.get("tier") == forced_tier
        and previous.get("source_sha256") == source_sha
        and previous.get("hr_path") == hr_rel.as_posix()
        and previous.get("lr_path") == lr_rel.as_posix()
        and hr_path.is_file()
        and lr_path.is_file()
        and previous.get("hr_sha256") == sha256_file(hr_path)
        and previous.get("lr_sha256") == sha256_file(lr_path)
    )
    if not previous_valid:
        with Image.open(source_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        if image.width < HR_SIZE or image.height < HR_SIZE or image.width != image.height:
            raise ValueError(f"Expected square source at least {HR_SIZE}px: {source_path}")
        hr = image.resize((HR_SIZE, HR_SIZE), Image.Resampling.BICUBIC)
        lr, actual_tier = degrade_hr512_to_lr128_uint8(
            hr,
            base_seed=base_seed,
            epoch=epoch,
            image_id=canonical_id,
            forced_tier=forced_tier,
        )
        if actual_tier != forced_tier:
            raise RuntimeError(f"Expected tier {forced_tier}, got {actual_tier}")
        save_offline_lr_png(hr, hr_path)
        save_offline_lr_png(lr, lr_path)

    with Image.open(hr_path) as hr_img, Image.open(lr_path) as lr_img:
        if hr_img.size != (HR_SIZE, HR_SIZE) or lr_img.size != (LR_SIZE, LR_SIZE):
            raise ValueError(f"Pair has wrong dimensions: {stem}")
        if hr_img.mode != "RGB" or lr_img.mode != "RGB":
            raise ValueError(f"Pair has wrong mode: {stem}")

    return {
        "source": row["source"],
        "image_id": row["image_id"],
        "split": row["split"],
        "tier": forced_tier,
        "hr_path": hr_rel.as_posix(),
        "lr_path": lr_rel.as_posix(),
        "source_sha256": source_sha,
        "hr_sha256": sha256_file(hr_path),
        "lr_sha256": sha256_file(lr_path),
    }


def _compute_digests(rows: list[dict[str, str]]) -> tuple[str, str]:
    content_digest = hashlib.sha256(
        "\n".join(
            f"{r['source']},{r['image_id']},{r['tier']},{r['hr_sha256']},{r['lr_sha256']}"
            for r in rows
        ).encode("utf-8")
    ).hexdigest()
    hr_lr_content_digest = hashlib.sha256(
        "\n".join(
            f"{r['source']},{r['image_id']},{r['hr_sha256']},{r['lr_sha256']}"
            for r in rows
        ).encode("utf-8")
    ).hexdigest()
    return content_digest, hr_lr_content_digest


def build_frozen_subset(
    *,
    name: str,
    rows: list[dict[str, str]],
    tiers: list[str],
    roots: dict[str, Path],
    output_dir: Path,
    base_seed: int,
    epoch: int,
    manifest_sha: str,
    workers: int = 1,
    allow_unpinned_env: bool = False,
    extra_recipe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not allow_unpinned_env:
        check_pinned_environment()
    if workers < 1:
        raise ValueError("workers must be positive")
    if len(rows) != len(tiers) or not rows:
        raise ValueError("rows and tiers must be non-empty and match in length")

    selected_ids = [f"{r['source']}:{r['image_id']}" for r in rows]
    forced_tier_value: str | None = tiers[0] if len(set(tiers)) == 1 else "per_row_calibration"
    recipe = {
        "benchmark_name": name,
        "manifest_sha256": manifest_sha,
        "selected_ids_sha256": hashlib.sha256("\n".join(selected_ids).encode("utf-8")).hexdigest(),
        "count": len(rows),
        "splits": sorted({r["split"] for r in rows}),
        "epoch": int(epoch),
        **recipe_metadata(forced_tier=forced_tier_value, base_seed=base_seed),
    }
    if extra_recipe:
        recipe.update(extra_recipe)

    recipe_path = output_dir / "recipe.json"
    if recipe_path.exists():
        existing = json.loads(recipe_path.read_text(encoding="utf-8"))
        if existing != recipe:
            raise ValueError(f"Output directory {output_dir} belongs to a different Track B recipe")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"Nonempty output directory has no recipe.json: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")

    pairs_csv = output_dir / "pairs.csv"
    previous_rows: dict[str, dict[str, str]] = {}
    if pairs_csv.is_file():
        with pairs_csv.open(newline="", encoding="utf-8") as stream:
            previous_rows = {
                f"{r['source']}:{r['image_id']}": r for r in csv.DictReader(stream)
            }

    tasks = [
        (
            row,
            str(roots[row["source"]]),
            str(output_dir),
            int(base_seed),
            int(epoch),
            tier,
            previous_rows.get(f"{row['source']}:{row['image_id']}"),
        )
        for row, tier in zip(rows, tiers)
    ]

    if workers == 1:
        _init_worker()
        completed = [_build_one_pair(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            completed = list(pool.map(_build_one_pair, tasks, chunksize=8))

    tmp_csv = pairs_csv.with_suffix(".tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(completed)
    tmp_csv.replace(pairs_csv)

    content_digest, hr_lr_digest = _compute_digests(completed)
    summary = {
        "name": name,
        "pairs": len(completed),
        "tier_counts": {t: sum(1 for r in completed if r["tier"] == t) for t in sorted(set(tiers))},
        "base_seed": int(base_seed),
        "epoch": int(epoch),
        "pairs_csv_sha256": sha256_file(pairs_csv),
        "recipe_json_sha256": sha256_file(recipe_path),
        "content_digest": content_digest,
        "hr_lr_content_digest": hr_lr_digest,
        "runtime_versions": runtime_versions(),
        "output_dir": str(output_dir.resolve()),
    }
    (output_dir / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_benchmark_from_json(
    *,
    name: str,
    manifest: Path,
    sources: Path,
    benchmark_json: Path,
    tier: str,
    base_seed: int,
    output_dir: Path,
    workers: int = 1,
    source_roots: list[str] | None = None,
    allow_unpinned_env: bool = False,
) -> dict[str, Any]:
    _, by_key, roots, manifest_sha = load_validated_manifest(manifest, sources, source_roots)
    frozen = json.loads(benchmark_json.read_text(encoding="utf-8"))
    if frozen["manifest_sha256"] != manifest_sha:
        raise ValueError("Benchmark JSON manifest_sha256 differs from manifest.csv")
    selected_ids = frozen["ids"]
    if len(selected_ids) != frozen["count"] or len(selected_ids) != len(set(selected_ids)):
        raise ValueError("Invalid benchmark ID list")
    missing = set(selected_ids) - set(by_key)
    if missing:
        raise ValueError(f"Benchmark references IDs missing from manifest: {sorted(missing)[:5]}")
    rows = [by_key[k] for k in selected_ids]
    if any(row["split"] != frozen["split"] for row in rows):
        raise ValueError("Benchmark IDs do not match expected split")
    return build_frozen_subset(
        name=name,
        rows=rows,
        tiers=[tier] * len(rows),
        roots=roots,
        output_dir=output_dir,
        base_seed=base_seed,
        epoch=0,
        manifest_sha=manifest_sha,
        workers=workers,
        allow_unpinned_env=allow_unpinned_env,
        extra_recipe={"benchmark_json_sha256": sha256_file(benchmark_json)},
    )


def build_calibration_pairs(
    *,
    manifest: Path,
    sources: Path,
    output_dir: Path,
    workers: int = 1,
    source_roots: list[str] | None = None,
    allow_unpinned_env: bool = False,
) -> dict[str, Any]:
    cal_spec = select_calibration_8(manifest, sources)
    _, by_key, roots, manifest_sha = load_validated_manifest(manifest, sources, source_roots)
    rows = [by_key[e["canonical_id"]] for e in cal_spec["entries"]]
    tiers = [e["assigned_tier"] for e in cal_spec["entries"]]
    summary = build_frozen_subset(
        name="calibration_8",
        rows=rows,
        tiers=tiers,
        roots=roots,
        output_dir=output_dir,
        base_seed=CALIBRATION_BASE_SEED,
        epoch=0,
        manifest_sha=manifest_sha,
        workers=workers,
        allow_unpinned_env=allow_unpinned_env,
        extra_recipe={"calibration_selection": cal_spec},
    )
    (output_dir / "calibration_manifest.json").write_text(
        json.dumps({**cal_spec, "summary": summary}, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_all_b1_benchmarks(
    *,
    manifest: Path,
    sources: Path,
    val_benchmark: Path,
    test_benchmark: Path,
    output_root: Path,
    workers: int = 4,
    source_roots: list[str] | None = None,
    allow_unpinned_env: bool = False,
) -> dict[str, Any]:
    if not allow_unpinned_env:
        check_pinned_environment()
    results: dict[str, Any] = {}
    results["calibration_8"] = build_calibration_pairs(
        manifest=manifest,
        sources=sources,
        output_dir=output_root / "calibration_8",
        workers=workers,
        source_roots=source_roots,
        allow_unpinned_env=allow_unpinned_env,
    )
    for split, bench_json in (("val", val_benchmark), ("test", test_benchmark)):
        prefix = "val256" if split == "val" else "test"
        for tier in ("mild", "medium", "severe"):
            name = f"{prefix}_{tier}"
            results[name] = build_benchmark_from_json(
                name=name,
                manifest=manifest,
                sources=sources,
                benchmark_json=bench_json,
                tier=tier,
                base_seed=BENCHMARK_SEEDS[(split, tier)],
                output_dir=output_root / name,
                workers=workers,
                source_roots=source_roots,
                allow_unpinned_env=allow_unpinned_env,
            )
    manifest_index = {
        "runtime_versions": runtime_versions(),
        "benchmarks": results,
    }
    (output_root / "b1_benchmarks_index.json").write_text(
        json.dumps(manifest_index, indent=2) + "\n", encoding="utf-8"
    )
    return manifest_index


def verify_frozen_subset(
    *,
    name: str,
    bench_dir: Path,
    index_entry: dict[str, Any],
    expected_count: int | None = None,
    expected_splits: list[str] | None = None,
    expected_manifest_sha: str | None = None,
    expected_selected_ids: list[str] | None = None,
    expected_tiers: list[str] | None = None,
    expected_base_seed: int | None = None,
    expected_epoch: int = 0,
    workers: int = 8,
) -> dict[str, Any]:
    """Verify frozen benchmark metadata, CSV/recipe hashes, splits, file counts, and binary PNG hashes."""
    bench_resolved = bench_dir.resolve()
    recipe_path = bench_resolved / "recipe.json"
    pairs_csv = bench_resolved / "pairs.csv"
    manifest_summary_path = bench_resolved / "manifest_summary.json"
    for required in (recipe_path, pairs_csv):
        if not required.exists():
            raise FileNotFoundError(f"Missing frozen benchmark artifact for {name}: {required}")

    actual_recipe_sha = sha256_file(recipe_path)
    actual_pairs_sha = sha256_file(pairs_csv)
    if index_entry.get("recipe_json_sha256") != actual_recipe_sha:
        raise ValueError(
            f"{name}: recipe.json SHA-256 mismatch "
            f"(index={index_entry.get('recipe_json_sha256')}, actual={actual_recipe_sha})"
        )
    if index_entry.get("pairs_csv_sha256") != actual_pairs_sha:
        raise ValueError(
            f"{name}: pairs.csv SHA-256 mismatch "
            f"(index={index_entry.get('pairs_csv_sha256')}, actual={actual_pairs_sha})"
        )

    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if recipe.get("benchmark_name") != name:
        raise ValueError(f"{name}: recipe benchmark_name={recipe.get('benchmark_name')}")
    if recipe.get("epoch") != int(expected_epoch) or index_entry.get("epoch") != int(expected_epoch):
        raise ValueError(f"{name}: epoch mismatch (recipe={recipe.get('epoch')}, index={index_entry.get('epoch')})")
    if expected_manifest_sha is not None and recipe.get("manifest_sha256") != expected_manifest_sha:
        raise ValueError(
            f"{name}: manifest SHA-256 mismatch (recipe={recipe.get('manifest_sha256')}, expected={expected_manifest_sha})"
        )
    if expected_base_seed is not None and (
        recipe.get("base_seed") != int(expected_base_seed)
        or index_entry.get("base_seed") != int(expected_base_seed)
    ):
        raise ValueError(
            f"{name}: base_seed mismatch (recipe={recipe.get('base_seed')}, index={index_entry.get('base_seed')})"
        )
    if expected_count is not None and (
        recipe.get("count") != expected_count or index_entry.get("pairs") != expected_count
    ):
        raise ValueError(
            f"{name}: expected count {expected_count}, got recipe={recipe.get('count')} index={index_entry.get('pairs')}"
        )
    if expected_splits is not None and recipe.get("splits") != sorted(expected_splits):
        raise ValueError(
            f"{name}: splits mismatch (recipe={recipe.get('splits')}, expected={sorted(expected_splits)})"
        )

    with pairs_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not set(PAIR_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"{name}: pairs.csv missing required columns")
        rows = list(reader)

    if len(rows) != recipe.get("count") or (expected_count is not None and len(rows) != expected_count):
        raise ValueError(f"{name}: pairs.csv row count {len(rows)} != expected {expected_count or recipe.get('count')}")

    actual_splits = sorted({r["split"] for r in rows})
    if actual_splits != recipe.get("splits"):
        raise ValueError(f"{name}: CSV splits {actual_splits} != recipe splits {recipe.get('splits')}")
    if expected_splits is not None and actual_splits != sorted(expected_splits):
        raise ValueError(f"{name}: CSV splits {actual_splits} != expected {sorted(expected_splits)}")

    actual_ids = [f"{r['source']}:{r['image_id']}" for r in rows]
    expected_selected_sha = hashlib.sha256("\n".join(actual_ids).encode("utf-8")).hexdigest()
    if recipe.get("selected_ids_sha256") != expected_selected_sha:
        raise ValueError(f"{name}: selected_ids_sha256 mismatch")
    if expected_selected_ids is not None and actual_ids != expected_selected_ids:
        raise ValueError(f"{name}: selected IDs differ from benchmark specification")

    if expected_tiers is not None and [r["tier"] for r in rows] != expected_tiers:
        raise ValueError(f"{name}: row tiers differ from specification")

    hr_files: list[Path] = []
    lr_files: list[Path] = []
    for r in rows:
        hr_file = (bench_resolved / r["hr_path"]).resolve()
        lr_file = (bench_resolved / r["lr_path"]).resolve()
        hr_file.relative_to(bench_resolved / r["split"] / "hr")
        lr_file.relative_to(bench_resolved / r["split"] / "lr")
        if not hr_file.is_file() or not lr_file.is_file():
            raise FileNotFoundError(f"{name}: missing pair file {hr_file} or {lr_file}")
        hr_files.append(hr_file)
        lr_files.append(lr_file)

    if len(set(hr_files)) != len(rows) or len(set(lr_files)) != len(rows):
        raise ValueError(f"{name}: duplicate hr_path or lr_path entries in pairs.csv")

    hr_set = set(hr_files)
    lr_set = set(lr_files)
    if hr_set & lr_set:
        raise ValueError(f"{name}: hr_path and lr_path overlap")

    actual_all_pngs = {p.resolve() for p in bench_resolved.rglob("*.png")}
    if actual_all_pngs != (hr_set | lr_set):
        raise ValueError(
            f"{name}: PNG file set mismatch on disk (found={len(actual_all_pngs)}, expected={2 * len(rows)})"
        )

    def _hash_pair(item: tuple[dict[str, str], Path, Path]) -> str | None:
        row, hpath, lpath = item
        if sha256_file(hpath) != row["hr_sha256"]:
            return f"hr_sha256 mismatch for {row['source']}:{row['image_id']}"
        if sha256_file(lpath) != row["lr_sha256"]:
            return f"lr_sha256 mismatch for {row['source']}:{row['image_id']}"
        return None

    items = list(zip(rows, hr_files, lr_files))
    if workers > 1 and len(items) > 16:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            errors = [err for err in pool.map(_hash_pair, items) if err is not None]
    else:
        errors = [err for err in (_hash_pair(it) for it in items) if err is not None]
    if errors:
        raise ValueError(f"{name}: binary PNG hash verification failed: {errors[0]}")

    content_digest, hr_lr_digest = _compute_digests(rows)
    if index_entry.get("content_digest") != content_digest:
        raise ValueError(
            f"{name}: content_digest mismatch "
            f"(index={index_entry.get('content_digest')}, actual={content_digest})"
        )
    if index_entry.get("hr_lr_content_digest") != hr_lr_digest:
        raise ValueError(
            f"{name}: hr_lr_content_digest mismatch "
            f"(index={index_entry.get('hr_lr_content_digest')}, actual={hr_lr_digest})"
        )

    if manifest_summary_path.is_file():
        msum = json.loads(manifest_summary_path.read_text(encoding="utf-8"))
        for key in (
            "pairs",
            "base_seed",
            "epoch",
            "pairs_csv_sha256",
            "recipe_json_sha256",
            "content_digest",
            "hr_lr_content_digest",
        ):
            if msum.get(key) != index_entry.get(key):
                raise ValueError(f"{name}: manifest_summary.json {key} disagrees with index")

    return {
        "name": name,
        "verified": True,
        "count": len(rows),
        "hr_png_count": len(hr_set),
        "lr_png_count": len(lr_set),
        "splits": actual_splits,
        "tier_counts": {t: sum(1 for r in rows if r["tier"] == t) for t in sorted({r["tier"] for r in rows})},
        "recipe_json_sha256": actual_recipe_sha,
        "pairs_csv_sha256": actual_pairs_sha,
        "content_digest": content_digest,
        "hr_lr_content_digest": hr_lr_digest,
    }


def verify_frozen_benchmarks(
    *,
    bench_root: Path,
    manifest: Path,
    sources: Path,
    val_benchmark: Path,
    test_benchmark: Path,
    workers: int = 8,
) -> dict[str, Any]:
    """Verify all 7 frozen Track B benchmarks strictly from hashes without decoding/inferring test images."""
    index_path = bench_root / "b1_benchmarks_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Benchmark index missing: {index_path}")

    index_sha = sha256_file(index_path)
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    benchmarks = index_data.get("benchmarks", {})

    expected_names = (
        "calibration_8",
        "val256_mild",
        "val256_medium",
        "val256_severe",
        "test_mild",
        "test_medium",
        "test_severe",
    )
    missing = [n for n in expected_names if n not in benchmarks]
    if missing:
        raise ValueError(f"Benchmark index missing required entries: {missing}")

    manifest_sha = sha256_file(manifest)
    metadata = json.loads(sources.read_text(encoding="utf-8"))
    if metadata["combined_manifest_sha256"] != manifest_sha:
        raise ValueError("Manifest checksum differs from sources.json")
    with manifest.open(newline="", encoding="utf-8") as stream:
        manifest_rows = {f"{r['source']}:{r['image_id']}": r for r in csv.DictReader(stream)}

    cal_spec = select_calibration_8(manifest, sources)
    cal_ids = [e["canonical_id"] for e in cal_spec["entries"]]
    cal_tiers = [e["assigned_tier"] for e in cal_spec["entries"]]
    for cid in cal_ids:
        if manifest_rows[cid]["split"] != "train":
            raise ValueError(f"Calibration ID {cid} does not belong to train split")

    verified: dict[str, Any] = {}
    verified["calibration_8"] = verify_frozen_subset(
        name="calibration_8",
        bench_dir=bench_root / "calibration_8",
        index_entry=benchmarks["calibration_8"],
        expected_count=8,
        expected_splits=["train"],
        expected_manifest_sha=manifest_sha,
        expected_selected_ids=cal_ids,
        expected_tiers=cal_tiers,
        expected_base_seed=CALIBRATION_BASE_SEED,
        workers=workers,
    )

    for split, bench_json, prefix in (
        ("val", val_benchmark, "val256"),
        ("test", test_benchmark, "test"),
    ):
        spec = json.loads(bench_json.read_text(encoding="utf-8"))
        if spec["manifest_sha256"] != manifest_sha or spec["split"] != split:
            raise ValueError(f"Benchmark spec {bench_json} inconsistent with manifest or split={split}")
        ids = spec["ids"]
        if len(ids) != spec["count"]:
            raise ValueError(f"Benchmark spec {bench_json} count mismatch")
        for cid in ids:
            if manifest_rows[cid]["split"] != split:
                raise ValueError(f"Benchmark ID {cid} does not belong to split={split}")
        for tier in ("mild", "medium", "severe"):
            name = f"{prefix}_{tier}"
            verified[name] = verify_frozen_subset(
                name=name,
                bench_dir=bench_root / name,
                index_entry=benchmarks[name],
                expected_count=len(ids),
                expected_splits=[split],
                expected_manifest_sha=manifest_sha,
                expected_selected_ids=ids,
                expected_tiers=[tier] * len(ids),
                expected_base_seed=BENCHMARK_SEEDS[(split, tier)],
                workers=workers,
            )

    return {
        "verified": True,
        "bench_root": str(bench_root.resolve()),
        "b1_benchmarks_index_sha256": index_sha,
        "manifest_sha256": manifest_sha,
        "benchmarks": verified,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    parser.add_argument("--val-benchmark", type=Path, default=Path("benchmarks/celebahq_val_256.json"))
    parser.add_argument("--test-benchmark", type=Path, default=Path("benchmarks/celebahq_test_2824.json"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--source-root", dest="source_roots", action="append")
    parser.add_argument("--allow-unpinned-env", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        out = verify_frozen_benchmarks(
            bench_root=args.output_root,
            manifest=args.manifest,
            sources=args.sources,
            val_benchmark=args.val_benchmark,
            test_benchmark=args.test_benchmark,
            workers=args.workers,
        )
    else:
        out = build_all_b1_benchmarks(
            manifest=args.manifest,
            sources=args.sources,
            val_benchmark=args.val_benchmark,
            test_benchmark=args.test_benchmark,
            output_root=args.output_root,
            workers=args.workers,
            source_roots=args.source_roots,
            allow_unpinned_env=args.allow_unpinned_env,
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
