import json
from pathlib import Path

def main():
    report_file = Path("runs/track_b_b3_v1/reports/b3_train_report_summary.json")
    if not report_file.exists():
        report_file = Path("runs/track_b_b3_v1/reports/b3_train_report.json")
    report = json.loads(report_file.read_text())

    print("=== B3 Train Report Summary ===")
    print("Phase:", report.get("phase"))
    print("Timestamp:", report.get("timestamp"))
    print("All models completed:", report.get("all_models_completed"))
    print("Guardrails:", json.dumps(report.get("guardrails"), indent=2))

    for arch, m in report.get("models", {}).items():
        print(f"\n{'='*20} {arch.upper()} {'='*20}")
        print("Status:", m.get("status"))
        print("Adaptation steps:", m.get("adaptation_steps_completed"))
        print("Optimizer steps:", m.get("optimizer_steps_completed"))
        print("Total skips:", m.get("total_skips"))
        print("AMP skips count:", len(m.get("amp_skips", [])))
        for s in m.get("amp_skips", []):
            print(f"  - Step {s.get('step')}: sample={s.get('sample_id')}, tier={s.get('tier')}, scale {s.get('amp_scale_before')} -> {s.get('amp_scale_after')}")
        print("Wall hours:", m.get("total_wall_hours"))
        print("Avg step seconds:", m.get("average_step_seconds"))
        print("Step 0 score:", m.get("step0_baseline_score"))
        print("Best candidate step:", m.get("best_candidate_step"))
        print("Best candidate score:", m.get("best_candidate_score"))
        print("Delta vs Step 0:", m.get("score_delta_vs_step0"))
        print("Best checkpoint SHA:", m.get("best_checkpoint_sha256"))
        print("Latest checkpoint SHA:", m.get("latest_checkpoint_sha256"))
        print("Best candidate details:")
        print(json.dumps(m.get("best_candidate"), indent=2))

if __name__ == "__main__":
    main()
