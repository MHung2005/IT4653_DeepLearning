"""Compute exact GPU duration breakdown for initial B3, B3.1, and reruns
using train_log.jsonl step seconds, val_step_*.json wall seconds, and training_summary.json.
All USD figures computed from GPU duration are explicitly labeled as estimates.
"""

from __future__ import annotations

import json
from pathlib import Path

GPU_RATES_USD_PER_HR = {
    "sparnet": ("Tesla T4", 0.59),
    "psfrgan": ("Tesla T4", 0.59),
    "hifacegan": ("NVIDIA L4", 0.80),
}

# Exact container-start line numbers identified from cold-step latency spikes (>3.0s)
SEGMENT_BOUNDS = {
    "sparnet": [
        ("Initial B3 (steps 1..14061)", 1, 14061, range(1000, 15000, 1000)),
        ("B3.1 Resume #1 (steps 14061..15220, preempted)", 14062, 15222, [15000]),
        ("B3.1 Resume #2 (steps 15201..25000, 20 dup steps)", 15223, 25025, range(16000, 26000, 1000)),
    ],
    "psfrgan": [
        ("Initial B3 part 1 (steps 1..7000, preempted before val 7k)", 1, 7000, range(1000, 7000, 1000)),
        ("Initial B3 part 2 (steps 7001..14866, auto-resumed)", 7001, 14866, range(8000, 15000, 1000)),
        ("B3.1 Resume #1 (steps 14866..15603, preempted)", 14867, 15604, [15000]),
        ("B3.1 Resume #2 (steps 15601..25000, 3 dup steps)", 15605, 25007, range(16000, 26000, 1000)),
    ],
    "hifacegan": [
        ("Initial B3 (steps 1..13410)", 1, 13410, range(1000, 14000, 1000)),
        ("B3.1 Resume #1 (steps 13410..25000, 0 dup steps)", 13411, 25005, range(14000, 26000, 1000)),
    ],
}


def main():
    out = {}
    grand_initial_usd = 0.0
    grand_b31_usd = 0.0
    grand_total_usd = 0.0

    for arch in ("sparnet", "psfrgan", "hifacegan"):
        gpu_name, rate = GPU_RATES_USD_PER_HR[arch]
        arch_dir = Path(f"runs/track_b_b3_v1/{arch}")
        summary = json.loads((arch_dir / "training_summary.json").read_text())

        # Load train_log line seconds
        line_secs = {}
        with (arch_dir / "train_log.jsonl").open() as f:
            for idx, line in enumerate(f, 1):
                r = json.loads(line)
                line_secs[idx] = float(r.get("seconds", 0.0))

        # Load val_step wall seconds
        val_secs = {}
        for vf in arch_dir.glob("val_step_*.json"):
            d = json.loads(vf.read_text())
            val_secs[int(d["adaptation_step"])] = float(d.get("total_val_wall_seconds", 0.0))

        segs_out = []
        init_sec = 0.0
        b31_sec = 0.0

        for label, s_line, e_line, val_steps in SEGMENT_BOUNDS[arch]:
            t_sec = sum(line_secs.get(i, 0.0) for i in range(s_line, e_line + 1))
            v_sec = sum(val_secs.get(st, 0.0) for st in val_steps)
            tot_sec = t_sec + v_sec
            hrs = tot_sec / 3600.0
            est_usd = hrs * rate
            segs_out.append({
                "segment": label,
                "lines": [s_line, e_line],
                "train_step_seconds": round(t_sec, 2),
                "val_wall_seconds": round(v_sec, 2),
                "combined_gpu_seconds": round(tot_sec, 2),
                "combined_gpu_hours": round(hrs, 4),
                "estimated_cost_usd": round(est_usd, 4),
            })
            if label.startswith("Initial B3"):
                init_sec += tot_sec
            else:
                b31_sec += tot_sec

        # Also note summary.total_wall_seconds (covers ONLY the final resumed container run!)
        final_run_wall_sec = float(summary.get("total_wall_seconds", 0.0))
        final_run_wall_hrs = final_run_wall_sec / 3600.0

        init_hrs = init_sec / 3600.0
        b31_hrs = b31_sec / 3600.0
        tot_hrs = init_hrs + b31_hrs
        init_usd = init_hrs * rate
        b31_usd = b31_hrs * rate
        tot_usd = tot_hrs * rate

        grand_initial_usd += init_usd
        grand_b31_usd += b31_usd
        grand_total_usd += tot_usd

        out[arch] = {
            "gpu": gpu_name,
            "rate_usd_per_hr_estimate": rate,
            "segments": segs_out,
            "initial_b3_hours_from_logs": round(init_hrs, 4),
            "initial_b3_cost_usd_estimate": round(init_usd, 2),
            "b31_hours_from_logs": round(b31_hrs, 4),
            "b31_cost_usd_estimate": round(b31_usd, 2),
            "cumulative_b3_plus_b31_hours": round(tot_hrs, 4),
            "cumulative_b3_plus_b31_cost_usd_estimate": round(tot_usd, 2),
            "summary_final_resumed_run_wall_hours": round(final_run_wall_hrs, 4),
            "summary_final_resumed_run_cost_usd_estimate": round(final_run_wall_hrs * rate, 2),
        }

    out["totals_estimate"] = {
        "initial_b3_usd_estimate": round(grand_initial_usd, 2),
        "b31_usd_estimate": round(grand_b31_usd, 2),
        "cumulative_b3_plus_b31_usd_estimate": round(grand_total_usd, 2),
    }

    Path("runs/track_b_b3_v1/reports/b4_preflight_cost_audit.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
