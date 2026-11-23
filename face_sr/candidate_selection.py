"""Candidate selection protocol and atomic registry management for Track B Phase B3."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any


SELECTION_METRIC = "macro_mean_lpips"
SELECTION_DIRECTION = "lower_is_better"
SELECTION_TOLERANCE = 1e-4
TRAINABLE_ARCHS: tuple[str, ...] = ("sparnet", "hifacegan", "psfrgan")
VAL_TIERS: tuple[str, ...] = ("val256_mild", "val256_medium", "val256_severe")


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Atomically write JSON data by writing to a unique temporary file then renaming."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
    temp_path.write_text(json.dumps(data, indent=indent) + "\n", encoding="utf-8")
    temp_path.replace(path)


def evaluate_candidate_selection(
    *,
    best_candidate: dict[str, Any],
    new_candidate: dict[str, Any],
    tolerance: float = SELECTION_TOLERANCE,
) -> tuple[bool, str]:
    """Evaluate whether new_candidate defeats best_candidate under Track B selection rules.

    Rules:
    - Selection metric: macro_mean_lpips (lower is better).
    - If new_score or best_score is non-finite, raise FloatingPointError.
    - If new_score < best_score - tolerance:
        new_candidate strictly defeats best_candidate -> (True, "strict_improvement").
    - If abs(new_score - best_score) <= tolerance:
        Tie within +/- tolerance: checkpoint with smaller adaptation_step wins.
        If new_step < best_step -> (True, "tie_broken_by_smaller_step").
        Else (new_step >= best_step) -> (False, "tie_retains_earlier_step").
        (Step 0 has adaptation_step=0, hence Step 0 wins all ties against later steps).
    - If new_score > best_score + tolerance:
        Regression -> (False, "regression").
    """
    best_score = float(best_candidate.get(SELECTION_METRIC, float("nan")))
    new_score = float(new_candidate.get(SELECTION_METRIC, float("nan")))

    if not math.isfinite(best_score):
        raise FloatingPointError(
            f"Non-finite best_score ({best_score}) for candidate step {best_candidate.get('adaptation_step')}"
        )
    if not math.isfinite(new_score):
        raise FloatingPointError(
            f"Non-finite new_score ({new_score}) for candidate step {new_candidate.get('adaptation_step')}"
        )

    best_step = int(best_candidate.get("adaptation_step", best_candidate.get("step", 0)))
    new_step = int(new_candidate.get("adaptation_step", new_candidate.get("step", 0)))

    diff = new_score - best_score

    # Strict improvement beyond tolerance
    if diff < -tolerance:
        return True, "strict_improvement"

    # Tie within +/- tolerance
    if abs(diff) <= tolerance:
        if new_step < best_step:
            return True, "tie_broken_by_smaller_step"
        return False, "tie_retains_earlier_step"

    # Regression
    return False, "regression"


def create_model_candidate_registry(
    *,
    architecture: str,
    step0_candidate: dict[str, Any],
    tolerance: float = SELECTION_TOLERANCE,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Create an architecture-specific candidate registry with Step 0 as initial baseline and best."""
    score = float(step0_candidate.get(SELECTION_METRIC, float("nan")))
    if not math.isfinite(score):
        raise FloatingPointError(f"Step 0 candidate has non-finite {SELECTION_METRIC}: {score}")

    step0_entry = dict(step0_candidate)
    step0_entry["is_step0_baseline"] = True
    step0_entry["adaptation_step"] = int(step0_entry.get("adaptation_step", step0_entry.get("step", 0)))

    registry: dict[str, Any] = {
        "schema_version": 2,
        "architecture": architecture,
        "phase": "B3_fine_tuning",
        "selection_metric": SELECTION_METRIC,
        "selection_direction": SELECTION_DIRECTION,
        "selection_tolerance": tolerance,
        "step0_baseline": step0_entry,
        "best_candidate": dict(step0_entry),
        "candidates": [dict(step0_entry)],
    }
    if output_path is not None:
        atomic_write_json(output_path, registry)
    return registry


def update_model_candidate_registry(
    *,
    registry_path: Path,
    new_candidate: dict[str, Any],
    tolerance: float = SELECTION_TOLERANCE,
) -> tuple[dict[str, Any], bool, str]:
    """Register a new candidate in model-specific registry using atomic write.

    Returns (updated_registry, new_candidate_won, decision_reason).
    """
    registry_path = Path(registry_path)
    if not registry_path.is_file():
        raise FileNotFoundError(f"Model candidate registry not found: {registry_path}")

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    best = registry["best_candidate"]

    candidate_entry = dict(new_candidate)
    new_step = int(candidate_entry.get("adaptation_step", candidate_entry.get("step", 0)))
    candidate_entry["adaptation_step"] = new_step
    candidate_entry["is_step0_baseline"] = (new_step == 0)

    # Check for duplicate registration
    existing_steps = [int(c.get("adaptation_step", c.get("step", -1))) for c in registry.get("candidates", [])]
    if new_step in existing_steps:
        return registry, False, "already_registered"

    new_wins, reason = evaluate_candidate_selection(
        best_candidate=best,
        new_candidate=candidate_entry,
        tolerance=tolerance,
    )
    candidate_entry["selection_decision_vs_best"] = {
        "defeated_best": new_wins,
        "reason": reason,
        "compared_against_best_step": int(best.get("adaptation_step", best.get("step", 0))),
        "compared_against_best_score": float(best[SELECTION_METRIC]),
        "score_diff": float(candidate_entry[SELECTION_METRIC]) - float(best[SELECTION_METRIC]),
    }

    if new_wins:
        candidate_entry["checkpoint_retained"] = True
        registry["best_candidate"] = dict(candidate_entry)
    else:
        candidate_entry["checkpoint_retained"] = False
        candidate_entry["checkpoint_path"] = None
        candidate_entry["checkpoint_sha256"] = None

    registry["candidates"].append(dict(candidate_entry))

    # Strict retention policy across candidates:
    # Only Step 0 and current best candidate retain checkpoints.
    best_step = int(registry["best_candidate"].get("adaptation_step", registry["best_candidate"].get("step", 0)))
    for c in registry["candidates"]:
        c_step = int(c.get("adaptation_step", c.get("step", 0)))
        if c.get("is_step0_baseline", False) or c_step == 0:
            c["checkpoint_retained"] = True
        elif c_step == best_step:
            c["checkpoint_retained"] = True
            c["checkpoint_path"] = registry["best_candidate"].get("checkpoint_path")
            c["checkpoint_sha256"] = registry["best_candidate"].get("checkpoint_sha256")
        else:
            c["checkpoint_retained"] = False
            c["checkpoint_path"] = None
            c["checkpoint_sha256"] = None

    atomic_write_json(registry_path, registry)
    return registry, new_wins, reason


def sanitize_model_candidate_registry(
    registry_or_path: dict[str, Any] | Path,
    *,
    best_pt_path: Path | str | None = None,
    best_sha256: str | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Ensure candidate registry strictly enforces checkpoint retention policy:
    - Step 0 retains source Track A checkpoint.
    - Only final best candidate points to best.pt with real SHA and checkpoint_retained=True.
    - All historical non-best candidates have checkpoint_retained=False and checkpoint_path=None.
    """
    if isinstance(registry_or_path, (str, Path)):
        p = Path(registry_or_path)
        reg = json.loads(p.read_text(encoding="utf-8"))
        save_path = output_path or p
    else:
        reg = dict(registry_or_path)
        save_path = output_path

    best = reg["best_candidate"]
    best_step = int(best.get("adaptation_step", best.get("step", 0)))

    if best_pt_path is not None:
        best["checkpoint_path"] = str(best_pt_path)
    if best_sha256 is not None:
        best["checkpoint_sha256"] = str(best_sha256)
    best["checkpoint_retained"] = True

    for c in reg.get("candidates", []):
        c_step = int(c.get("adaptation_step", c.get("step", 0)))
        if c.get("is_step0_baseline", False) or c_step == 0:
            c["checkpoint_retained"] = True
        elif c_step == best_step:
            c["checkpoint_retained"] = True
            if best_pt_path is not None:
                c["checkpoint_path"] = str(best_pt_path)
            if best_sha256 is not None:
                c["checkpoint_sha256"] = str(best_sha256)
        else:
            c["checkpoint_retained"] = False
            c["checkpoint_path"] = None
            c["checkpoint_sha256"] = None

    if save_path is not None:
        atomic_write_json(save_path, reg)
    return reg


def merge_candidate_registries(
    *,
    model_registries: dict[str, dict[str, Any] | Path],
    output_path: Path | None = None,
    bicubic_reference: dict[str, Any] | Path | None = None,
    tolerance: float = SELECTION_TOLERANCE,
) -> dict[str, Any]:
    """Merge model-specific candidate registries into unified candidate_registry.json."""
    merged_models: dict[str, Any] = {}
    for arch in TRAINABLE_ARCHS:
        if arch not in model_registries:
            raise KeyError(f"Missing registry for required architecture: {arch}")
        item = model_registries[arch]
        if isinstance(item, (str, Path)):
            reg_dict = json.loads(Path(item).read_text(encoding="utf-8"))
        else:
            reg_dict = dict(item)

        if reg_dict.get("architecture") != arch:
            raise ValueError(f"Registry architecture mismatch: expected {arch}, got {reg_dict.get('architecture')}")
        merged_models[arch] = {
            "selection_metric": SELECTION_METRIC,
            "selection_direction": SELECTION_DIRECTION,
            "selection_tolerance": tolerance,
            "step0_baseline": reg_dict["step0_baseline"],
            "best_candidate": reg_dict["best_candidate"],
            "candidates": reg_dict["candidates"],
        }

    bicubic_data: dict[str, Any] | None = None
    if bicubic_reference is not None:
        if isinstance(bicubic_reference, (str, Path)):
            bicubic_data = json.loads(Path(bicubic_reference).read_text(encoding="utf-8"))
        else:
            bicubic_data = dict(bicubic_reference)

    merged: dict[str, Any] = {
        "schema_version": 2,
        "phase": "B3_fine_tuning_merged",
        "selection_metric": SELECTION_METRIC,
        "selection_direction": SELECTION_DIRECTION,
        "selection_tolerance": tolerance,
        "bicubic_reference": bicubic_data,
        "models": merged_models,
    }
    if output_path is not None:
        atomic_write_json(output_path, merged)
    return merged
