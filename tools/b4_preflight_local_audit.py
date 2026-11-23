"""Local audit of B3/B3.1 logs:
1. Check PSFRGAN train_log.jsonl around step 7000 (events, timestamps, gaps, validation events).
2. Find all duplicated log segments after resume for SPARNet, PSFRGAN, HiFaceGAN.
3. Break down wall-clock run segments (initial B3, B3.1, any reruns) from log timestamps and summaries.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def parse_ts(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def audit_arch(arch: str) -> dict:
    arch_dir = Path(f"runs/track_b_b3_v1/{arch}")
    log_path = arch_dir / "train_log.jsonl"
    summary = json.loads((arch_dir / "training_summary.json").read_text(encoding="utf-8"))
    reg = json.loads((arch_dir / f"candidate_registry_{arch}.json").read_text(encoding="utf-8"))

    rows = []
    with log_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                obj["_line"] = line_no
                rows.append(obj)
            except Exception as e:
                rows.append({"_line": line_no, "_parse_error": str(e)})

    # Detect step regressions / duplicate segments and timestamp gaps (> 120s)
    segments = []
    cur_seg = None
    step_counts: dict[int, int] = {}
    dup_steps = []
    skip_events = []
    non_step_events = []

    prev_step = None
    prev_ts = None

    for r in rows:
        if "_parse_error" in r:
            continue
        step = r.get("adaptation_step", r.get("step", r.get("optimizer_steps_completed")))
        ts_str = r.get("timestamp")
        ts = parse_ts(ts_str)
        is_skip = bool(r.get("optimizer_step_skipped") or r.get("event") == "amp_overflow_skip")
        if is_skip:
            skip_events.append({
                "line": r["_line"],
                "step": step,
                "sample_id": r.get("sample_id"),
                "tier": r.get("tier"),
                "offset": r.get("offset"),
                "ts": ts_str,
            })

        if step is None:
            non_step_events.append({"line": r["_line"], "keys": list(r.keys()), "ts": ts_str})
            continue

        # Check if new segment started (step decreased OR time gap > 180s)
        new_seg_reason = None
        if cur_seg is None:
            new_seg_reason = "start"
        elif prev_step is not None and step < prev_step:
            new_seg_reason = f"step_rollback ({prev_step} -> {step})"
        elif prev_ts is not None and ts is not None and (ts - prev_ts) > 180.0:
            new_seg_reason = f"time_gap ({ts - prev_ts:.1f}s)"

        if new_seg_reason is not None:
            if cur_seg is not None:
                segments.append(cur_seg)
            cur_seg = {
                "reason": new_seg_reason,
                "start_line": r["_line"],
                "end_line": r["_line"],
                "start_step": step,
                "end_step": step,
                "start_ts": ts_str,
                "end_ts": ts_str,
                "start_ts_epoch": ts,
                "end_ts_epoch": ts,
                "count_lines": 1,
                "skip_lines": 1 if is_skip else 0,
            }
        else:
            cur_seg["end_line"] = r["_line"]
            cur_seg["end_step"] = step
            if ts_str:
                cur_seg["end_ts"] = ts_str
                cur_seg["end_ts_epoch"] = ts
            cur_seg["count_lines"] += 1
            if is_skip:
                cur_seg["skip_lines"] += 1

        if not is_skip:
            step_counts[step] = step_counts.get(step, 0) + 1
            if step_counts[step] > 1:
                dup_steps.append(step)

        prev_step = step
        if ts is not None:
            prev_ts = ts

    if cur_seg is not None:
        segments.append(cur_seg)

    # Compute durations for each segment
    for s in segments:
        if s["start_ts_epoch"] is not None and s["end_ts_epoch"] is not None:
            s["duration_seconds"] = round(s["end_ts_epoch"] - s["start_ts_epoch"], 2)
            s["duration_hours"] = round((s["end_ts_epoch"] - s["start_ts_epoch"]) / 3600.0, 4)
        else:
            s["duration_seconds"] = None
            s["duration_hours"] = None
        del s["start_ts_epoch"]
        del s["end_ts_epoch"]

    # Summarize duplicate step ranges
    dup_unique = sorted(set(dup_steps))
    dup_ranges = []
    if dup_unique:
        start = dup_unique[0]
        end = dup_unique[0]
        for x in dup_unique[1:]:
            if x == end + 1:
                end = x
            else:
                dup_ranges.append([start, end, end - start + 1])
                start = end = x
        dup_ranges.append([start, end, end - start + 1])

    val_steps_in_reg = sorted([c.get("adaptation_step") for c in reg.get("candidates", [])])
    val_files = sorted([int(p.stem.split("_")[-1]) for p in arch_dir.glob("val_step_*.json")])

    out = {
        "architecture": arch,
        "total_log_lines": len(rows),
        "unique_non_skip_steps": len(step_counts),
        "duplicate_step_count": len(dup_unique),
        "duplicate_step_ranges": dup_ranges,
        "segments": segments,
        "skip_events_count": len(skip_events),
        "summary_total_wall_seconds": summary.get("total_wall_seconds"),
        "summary_total_wall_hours": summary.get("total_wall_hours"),
        "val_steps_in_registry": val_steps_in_reg,
        "val_files_steps": val_files,
    }

    if arch == "psfrgan":
        # Inspect rows around step 7000
        around_7k = [
            {
                "line": r["_line"],
                "step": r.get("adaptation_step", r.get("step")),
                "offset": r.get("offset"),
                "ts": r.get("timestamp"),
                "loss_total": r.get("loss_total"),
                "skipped": r.get("optimizer_step_skipped"),
            }
            for r in rows
            if r.get("adaptation_step", r.get("step")) is not None
            and 6995 <= int(r.get("adaptation_step", r.get("step"))) <= 7005
        ]
        out["psfrgan_around_7000"] = around_7k

    return out


def main():
    report = {arch: audit_arch(arch) for arch in ("sparnet", "psfrgan", "hifacegan")}
    out_path = Path("runs/track_b_b3_v1/reports/b4_preflight_local_log_audit.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
