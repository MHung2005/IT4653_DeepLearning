import json

registry = json.loads(open("runs/track_b_b3_v1/candidate_registry.json").read())
print("Total models in registry:", len(registry.get("models", {})))
for arch, data in registry.get("models", {}).items():
    print(f"\n--- {arch} ---")
    print("Best candidate step:", data.get("best_candidate_step"))
    print("Best candidate SHA:", data.get("best_candidate_checkpoint_sha256"))
    candidates = data.get("candidates", [])
    print(f"Total candidates recorded: {len(candidates)}")
    retained = [c for c in candidates if c.get("checkpoint_retained")]
    print(f"Retained candidates count: {len(retained)}, steps: {[c['adaptation_step'] for c in retained]}")
    for c in retained:
        sha = (c.get("checkpoint_sha256") or "")[:12]
        print(f"  Retained step {c['adaptation_step']}: path={c.get('checkpoint_path')}, sha={sha}...")
