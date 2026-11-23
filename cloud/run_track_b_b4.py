"""Run Track B Phase B4: Official Final Test Evaluation on Modal.

Strict protocol:
- Reads locked config from runs/track_b_b3_v1/reports/b4_preflight_modal_lock.json.
- Gate 1 (pre-test): Verifies all 3 locked checkpoints (SHA-256, architecture, adaptation_step),
  PSFRGAN checkpoint['model_state'] parse_net.* inspection + locked FPN 10k SHA-256 +
  model.parse_net bit-exact state/eval/frozen verification, AND frozen test_{mild,medium,severe}
  manifests/hashes/2,824 unique IDs BEFORE any test inference starts.
- Single official evaluation pass in parallel:
  - T4: bicubic, sparnet (21k), psfrgan (21k + frozen FPN 10k)
  - L4: hifacegan (25k)
- Finalizes b4_final_test_report.json with cross-method ID checks and deltas vs Bicubic.
"""

from __future__ import annotations

import modal

CODE_ARCHIVE = "artifacts/face_sr_code.zip"
LOCK_JSON_LOCAL = "runs/track_b_b3_v1/reports/b4_preflight_modal_lock.json"
OUTPUT_RUN = "deep_learning_face_sr/track_b_b4_v1"
B1_BENCHMARKS_ROOT = "/runs/deep_learning_face_sr/track_b_b1_v1/benchmarks"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "numpy==1.26.4",
        "pillow==12.3.0",
        "lpips==0.1.4",
    )
    .run_commands('python -c "import lpips; lpips.LPIPS(net=\'alex\', version=\'0.1\')"')
    .add_local_file(CODE_ARCHIVE, "/root/face_sr_code.zip")
    .add_local_file(LOCK_JSON_LOCAL, "/root/b4_preflight_modal_lock.json")
)

app = modal.App("deep-face-sr-track-b-b4")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")


def _extract_code(project_dir: str = "/root/face_sr_project"):
    import os
    import shutil
    import sys
    import zipfile
    from pathlib import Path

    project = Path(project_dir)
    if project.exists():
        shutil.rmtree(project)
    project.mkdir(parents=True)
    with zipfile.ZipFile("/root/face_sr_code.zip") as archive:
        archive.extractall(project)
    os.chdir(project)
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return project


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/runs": runs_volume},
)
def verify_b4_pre_test_gate() -> dict:
    """Strict pre-test gate: verify all checkpoints, PSFRGAN FPN, and frozen test benchmarks."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    runs_volume.reload()
    _extract_code()

    # 1. Verify each trainable checkpoint in an isolated subprocess (no upstream models collision)
    model_checks = {}
    for arch in ("sparnet", "psfrgan", "hifacegan"):
        code = (
            "import json, torch\n"
            "from pathlib import Path\n"
            "from tools.b4_final_test_eval import load_locked_config, verify_and_load_locked_model\n"
            "cfg = load_locked_config(Path('/root/b4_preflight_modal_lock.json'))\n"
            f"_, meta, fpn = verify_and_load_locked_model('{arch}', cfg, torch.device('cpu'))\n"
            "print('__GATE_JSON__' + json.dumps({'meta': meta, 'fpn': fpn}))\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"PRE-TEST GATE FAILED for {arch} (halting BEFORE opening test_*):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        marker_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("__GATE_JSON__")]
        if not marker_line:
            raise RuntimeError(f"Missing gate output for {arch}:\n{proc.stdout}\n{proc.stderr}")
        model_checks[arch] = json.loads(marker_line[-1].removeprefix("__GATE_JSON__"))

    # 2. Verify frozen test_{mild,medium,severe} benchmarks against B1 index & data/manifest.csv
    from tools.b4_final_test_eval import verify_test_benchmarks

    bench_verif = verify_test_benchmarks(
        benchmarks_root=Path(B1_BENCHMARKS_ROOT),
        manifest_path=Path("data/manifest.csv"),
        expected_count=2824,
        workers=4,
    )

    out_dir = Path("/runs") / OUTPUT_RUN / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_payload = {
        "gate_status": "PASSED",
        "model_checks": model_checks,
        "benchmark_verification": {
            "manifest_sha256": bench_verif["manifest_sha256"],
            "b1_benchmarks_index_sha256": bench_verif["b1_benchmarks_index_sha256"],
            "expected_count_per_tier": bench_verif["expected_count_per_tier"],
            "all_tiers_share_identical_2824_hr_ids": bench_verif["all_tiers_share_identical_2824_hr_ids"],
            "tiers": {
                t: {
                    "count": bench_verif["tiers"][t]["count"],
                    "pairs_csv_sha256": bench_verif["tiers"][t]["pairs_csv_sha256"],
                    "recipe_json_sha256": bench_verif["tiers"][t]["recipe_json_sha256"],
                }
                for t in ("test_mild", "test_medium", "test_severe")
            },
        },
    }
    (out_dir / "b4_pre_test_gate.json").write_text(json.dumps(gate_payload, indent=2) + "\n", encoding="utf-8")
    runs_volume.commit()
    return gate_payload


def _run_b4_method_impl(method: str) -> dict:
    from pathlib import Path

    runs_volume.reload()
    _extract_code()

    from tools.b4_final_test_eval import evaluate_method_b4_test

    out_dir = Path("/runs") / OUTPUT_RUN
    res = evaluate_method_b4_test(
        method=method,
        lock_json=Path("/root/b4_preflight_modal_lock.json"),
        benchmarks_root=Path(B1_BENCHMARKS_ROOT),
        manifest_path=Path("data/manifest.csv"),
        output_dir=out_dir,
        workers=2,
    )
    runs_volume.commit()
    return {
        "method": res["method"],
        "device": res["device"],
        "macro_mean": res["macro_mean"],
        "eval_peak_vram_gb": res["eval_peak_vram_gb"],
        "total_inference_seconds": res["total_inference_seconds"],
        "total_wall_seconds": res["total_wall_seconds"],
    }


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=7200,
    volumes={"/runs": runs_volume},
)
def run_b4_t4(method: str) -> dict:
    if method not in ("bicubic", "sparnet", "psfrgan"):
        raise ValueError(f"T4 runner accepts bicubic/sparnet/psfrgan, got {method}")
    return _run_b4_method_impl(method)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=7200,
    volumes={"/runs": runs_volume},
)
def run_b4_hifacegan_l4() -> dict:
    return _run_b4_method_impl("hifacegan")


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=900,
    volumes={"/runs": runs_volume},
)
def finalize_b4_report() -> dict:
    from pathlib import Path

    runs_volume.reload()
    _extract_code()

    from tools.b4_final_test_eval import compile_b4_final_report

    report = compile_b4_final_report(
        output_dir=Path("/runs") / OUTPUT_RUN,
        lock_json=Path("/root/b4_preflight_modal_lock.json"),
        benchmarks_root=Path(B1_BENCHMARKS_ROOT),
        manifest_path=Path("data/manifest.csv"),
    )
    runs_volume.commit()
    return report


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=7200,
    volumes={"/runs": runs_volume},
)
def orchestrate_b4() -> dict:
    import json

    print("=" * 70, flush=True)
    print("Track B Phase B4: Detached Official Final Test Evaluation", flush=True)
    print("=" * 70, flush=True)

    print("[1/3] Running pre-test checkpoint, FPN, and frozen test benchmark gate...", flush=True)
    gate = verify_b4_pre_test_gate.remote()
    print("[GATE PASSED]", json.dumps(gate["benchmark_verification"], indent=2), flush=True)

    print("[2/3] Launching parallel B4 test evaluation (Bicubic/SPARNet/PSFRGAN on T4, HiFaceGAN on L4)...", flush=True)
    bic_call = run_b4_t4.spawn("bicubic")
    spar_call = run_b4_t4.spawn("sparnet")
    psfr_call = run_b4_t4.spawn("psfrgan")
    hif_call = run_b4_hifacegan_l4.spawn()

    for name, call in (("bicubic", bic_call), ("sparnet", spar_call), ("psfrgan", psfr_call), ("hifacegan", hif_call)):
        res = call.get()
        print(f"[{name.upper()} DONE]", json.dumps(res, indent=2), flush=True)

    print("[3/3] Compiling official B4 final report...", flush=True)
    report = finalize_b4_report.remote()
    print("=" * 70, flush=True)
    print("Track B Phase B4 Final Evaluation Complete!", flush=True)
    print("=" * 70, flush=True)
    return report


@app.local_entrypoint()
def main():
    import json
    from pathlib import Path

    print("=" * 70, flush=True)
    print("Track B Phase B4: Official Final Test Evaluation", flush=True)
    print("=" * 70, flush=True)

    # 1. Strict pre-test verification gate
    print("[1/3] Running pre-test checkpoint, FPN, and frozen test benchmark gate...", flush=True)
    gate = verify_b4_pre_test_gate.remote()
    print("[GATE PASSED]", json.dumps(gate["benchmark_verification"], indent=2), flush=True)
    print("[PSFRGAN FPN GATE]", json.dumps(gate["model_checks"]["psfrgan"]["fpn"], indent=2), flush=True)

    # 2. Launch single official test evaluation in parallel across 4 GPUs
    print("[2/3] Launching parallel B4 test evaluation (Bicubic/SPARNet/PSFRGAN on T4, HiFaceGAN on L4)...", flush=True)
    bic_call = run_b4_t4.spawn("bicubic")
    spar_call = run_b4_t4.spawn("sparnet")
    psfr_call = run_b4_t4.spawn("psfrgan")
    hif_call = run_b4_hifacegan_l4.spawn()

    for name, call in (("bicubic", bic_call), ("sparnet", spar_call), ("psfrgan", psfr_call), ("hifacegan", hif_call)):
        res = call.get()
        print(f"[{name.upper()} DONE]", json.dumps(res, indent=2), flush=True)

    # 3. Compile official B4 report & cross-verify IDs
    print("[3/3] Compiling official B4 final report...", flush=True)
    report = finalize_b4_report.remote()
    local_out = Path("runs/track_b_b4_v1/reports")
    local_out.mkdir(parents=True, exist_ok=True)
    (local_out / "b4_final_test_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("=" * 70, flush=True)
    print("Track B Phase B4 Final Evaluation Complete!", flush=True)
    print("=" * 70, flush=True)
