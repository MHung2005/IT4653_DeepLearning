"""Read-only Modal preflight script to lock Track B4 checkpoints.

Strictly read-only:
- Does NOT mount or touch any test_* files or dataset volumes.
- Does NOT modify weights, checkpoints, or registries on the volume.
- Computes actual SHA-256 on real bytes of best.pt (and PSFRGAN FPN checkpoint),
  inspects internal checkpoint metadata, cross-checks best_reference.json,
  candidate registries, and official B3 report, and checks for PSFRGAN 7k artifacts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

app = modal.App("deep-face-sr-b4-preflight-lock")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==1.26.4")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
)

ARCHS = ("sparnet", "psfrgan", "hifacegan")
EXPECTED_STEPS = {"sparnet": 21000, "psfrgan": 21000, "hifacegan": 25000}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_state_dict_tensors(state_dict: dict) -> str:
    import torch

    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        v = state_dict[k]
        h.update(k.encode("utf-8"))
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            h.update(str(t.dtype).encode("utf-8"))
            h.update(str(tuple(t.shape)).encode("utf-8"))
            h.update(t.numpy().tobytes())
        else:
            h.update(repr(v).encode("utf-8"))
    return h.hexdigest()


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={"/runs": runs_volume},
)
def verify_b4_checkpoints() -> dict:
    import torch

    b3_root = Path("/runs/deep_learning_face_sr/track_b_b3_v1")
    merged_registry = json.loads((b3_root / "candidate_registry.json").read_text(encoding="utf-8"))
    official_report = json.loads((b3_root / "reports" / "b3_train_report.json").read_text(encoding="utf-8"))

    results: dict = {
        "b3_root": str(b3_root),
        "test_touched": False,
        "models": {},
        "psfrgan_7k_search": {},
    }

    for arch in ARCHS:
        arch_dir = b3_root / arch
        best_pt = arch_dir / "best.pt"
        best_ref = json.loads((arch_dir / "best_reference.json").read_text(encoding="utf-8"))
        arch_reg = json.loads((arch_dir / f"candidate_registry_{arch}.json").read_text(encoding="utf-8"))
        summary = json.loads((arch_dir / "training_summary.json").read_text(encoding="utf-8"))
        report_entry = official_report["models"][arch]
        merged_entry = merged_registry["models"][arch]

        actual_sha = sha256_file(best_pt)
        actual_bytes = best_pt.stat().st_size

        ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
        ckpt_meta = {}
        tensor_dict_keys = {}
        for k, v in ckpt.items():
            if isinstance(v, dict):
                # Keep small metadata dicts, summarize large state dicts
                if any(isinstance(sub_v, torch.Tensor) for sub_v in v.values()):
                    tensor_dict_keys[k] = {
                        "num_keys": len(v),
                        "sample_keys": sorted(list(v.keys()))[:5],
                    }
                elif len(json.dumps(v, default=str)) < 2000:
                    ckpt_meta[k] = v
                else:
                    ckpt_meta[k] = f"<dict len={len(v)}>"
            elif isinstance(v, torch.Tensor):
                ckpt_meta[k] = f"<Tensor shape={tuple(v.shape)} dtype={v.dtype}>"
            else:
                ckpt_meta[k] = v

        # Find winning candidate in arch_reg and merged_entry
        arch_reg_best = arch_reg.get("best_candidate")
        merged_reg_best = merged_entry.get("best_candidate")
        retained_in_arch_reg = [
            {
                "adaptation_step": c.get("adaptation_step"),
                "checkpoint_path": c.get("checkpoint_path"),
                "checkpoint_sha256": c.get("checkpoint_sha256"),
                "is_step0_baseline": c.get("is_step0_baseline"),
            }
            for c in arch_reg.get("candidates", [])
            if c.get("checkpoint_retained")
        ]

        ckpt_arch = ckpt.get("architecture")
        ckpt_adapt_step = ckpt.get("adaptation_step", ckpt.get("step"))

        checks = {
            "expected_step_match": ckpt_adapt_step == EXPECTED_STEPS[arch],
            "arch_match_all": (
                ckpt_arch == arch
                and best_ref.get("architecture") == arch
                and report_entry.get("architecture") == arch
                and summary.get("architecture") == arch
            ),
            "step_match_all": (
                ckpt_adapt_step == best_ref.get("adaptation_step")
                and ckpt_adapt_step == arch_reg_best.get("adaptation_step")
                and ckpt_adapt_step == merged_reg_best.get("adaptation_step")
                and ckpt_adapt_step == report_entry.get("best_candidate_step")
                and ckpt_adapt_step == summary.get("best_candidate", {}).get("adaptation_step")
            ),
            "sha256_match_all": (
                actual_sha == best_ref.get("checkpoint_sha256")
                and actual_sha == arch_reg_best.get("checkpoint_sha256")
                and actual_sha == merged_reg_best.get("checkpoint_sha256")
                and actual_sha == report_entry.get("best_checkpoint_sha256")
                and actual_sha == summary.get("best_checkpoint_sha256")
            ),
        }

        model_info = {
            "modal_path": str(best_pt),
            "file_size_bytes": actual_bytes,
            "actual_sha256": actual_sha,
            "checkpoint_keys": sorted(list(ckpt.keys())),
            "checkpoint_metadata": ckpt_meta,
            "checkpoint_tensor_dicts": tensor_dict_keys,
            "best_reference": best_ref,
            "arch_registry_best_step": arch_reg_best.get("adaptation_step"),
            "arch_registry_best_sha256": arch_reg_best.get("checkpoint_sha256"),
            "merged_registry_best_step": merged_reg_best.get("adaptation_step"),
            "merged_registry_best_sha256": merged_reg_best.get("checkpoint_sha256"),
            "official_report_best_step": report_entry.get("best_candidate_step"),
            "official_report_best_sha256": report_entry.get("best_checkpoint_sha256"),
            "retained_candidates": retained_in_arch_reg,
            "checks": checks,
        }

        # Extra FPN verification for PSFRGAN
        if arch == "psfrgan":
            fpn_keys_in_ckpt = [k for k in ckpt.keys() if "fpn" in k.lower() or "parse" in k.lower()]
            fpn_state_keys_in_model = []
            for dict_name in ("model", "state_dict", "netG", "generator"):
                if dict_name in ckpt and isinstance(ckpt[dict_name], dict):
                    fpn_state_keys_in_model = [
                        k for k in ckpt[dict_name].keys() if "fpn" in k.lower() or "parse" in k.lower()
                    ]
                    if fpn_state_keys_in_model:
                        break

            fpn_ckpt_path = Path(
                summary.get("fpn_checkpoint")
                or report_entry.get("step0_baseline", {}).get("fpn_checkpoint")
                or "/runs/deep_learning_face_sr/psfrgan_gate_v1/fpn/latest.pt"
            )
            fpn_info: dict = {
                "fpn_keys_in_best_pt": fpn_keys_in_ckpt,
                "fpn_state_keys_in_generator_weights": fpn_state_keys_in_model[:10],
                "fpn_weights_embedded_in_best_pt": any(
                    "fpn" in k.lower() and isinstance(ckpt[k], dict) and any(isinstance(v, torch.Tensor) for v in ckpt[k].values())
                    for k in ckpt.keys()
                ),
                "fpn_checkpoint_path": str(fpn_ckpt_path),
                "fpn_checkpoint_exists": fpn_ckpt_path.exists(),
                "ckpt_recorded_fpn_sha256": ckpt.get("fpn_checkpoint_sha256"),
                "ckpt_recorded_fpn_state_hash": ckpt.get("fpn_state_hash"),
                "summary_fpn_checkpoint_sha256": summary.get("fpn_checkpoint_sha256"),
                "summary_fpn_initial_state_hash": summary.get("fpn_initial_state_hash"),
                "summary_fpn_final_state_hash": summary.get("fpn_final_state_hash"),
                "summary_fpn_frozen_verified": summary.get("fpn_frozen_verified"),
                "step0_fpn_checkpoint_sha256": report_entry.get("step0_baseline", {}).get("fpn_checkpoint_sha256"),
            }
            if fpn_ckpt_path.exists():
                fpn_actual_sha = sha256_file(fpn_ckpt_path)
                fpn_ckpt_obj = torch.load(fpn_ckpt_path, map_location="cpu", weights_only=False)
                fpn_info["fpn_actual_file_sha256"] = fpn_actual_sha
                fpn_info["fpn_file_size_bytes"] = fpn_ckpt_path.stat().st_size
                fpn_info["fpn_ckpt_keys"] = sorted(list(fpn_ckpt_obj.keys())) if isinstance(fpn_ckpt_obj, dict) else str(type(fpn_ckpt_obj))
                fpn_info["fpn_sha256_matches_step0_and_summary"] = (
                    fpn_actual_sha == fpn_info["step0_fpn_checkpoint_sha256"]
                    and (fpn_info["summary_fpn_checkpoint_sha256"] is None or fpn_actual_sha == fpn_info["summary_fpn_checkpoint_sha256"])
                )
            model_info["fpn_verification"] = fpn_info

        results["models"][arch] = model_info

    # Search PSFRGAN directory and whole B3 root for anything related to 7000
    psfr_dir = b3_root / "psfrgan"
    psfr_files = sorted([p.name for p in psfr_dir.iterdir()])
    val_step_files = sorted([p.name for p in psfr_dir.glob("val_step_*.json")])
    matching_7k = [str(p) for p in b3_root.rglob("*7000*")]
    results["psfrgan_7k_search"] = {
        "psfrgan_all_files": psfr_files,
        "psfrgan_val_step_files": val_step_files,
        "val_step_007000_exists": (psfr_dir / "val_step_007000.json").exists(),
        "any_7000_files_in_b3_root": matching_7k,
    }

    return results


@app.local_entrypoint()
def main():
    res = verify_b4_checkpoints.remote()
    out = Path("runs/track_b_b3_v1/reports/b4_preflight_modal_lock.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
