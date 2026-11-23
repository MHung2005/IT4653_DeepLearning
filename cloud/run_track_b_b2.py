"""Run Track B Phase B2: Zero-shot validation gate on Modal (T4 for bicubic/SPARNet/PSFRGAN, L4 for HiFaceGAN)."""

from __future__ import annotations

import modal


CODE_ARCHIVE = "artifacts/face_sr_code.zip"
OUTPUT_RUN = "deep_learning_face_sr/track_b_b2_v1"

B1_BENCHMARKS_ROOT = "/runs/deep_learning_face_sr/track_b_b1_v1/benchmarks"
B1_PROBE_REPORT = "/runs/deep_learning_face_sr/track_b_b1_v1/reports_b1_2/b1_2_probe_report.json"

SPARNET_CKPT = "/runs/deep_learning_face_sr/celebahq_l1_pilot_v2/sparnet/latest.pt"
HIFACE_CKPT = "/runs/deep_learning_face_sr/hifacegan_stable_gate_v2/hifacegan/latest.pt"
PSFRGAN_CKPT = "/runs/deep_learning_face_sr/psfrgan_gate_v1/psfrgan/step010000.pt"
FPN_CKPT = "/runs/deep_learning_face_sr/psfrgan_gate_v1/fpn/latest.pt"
EXPECTED_MANIFEST_SHA256 = "1b3c0a29d4618dbfa2c603e86f4ab713b64fb29f7679aacd86b270165d83e5c7"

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
    .add_local_file("tests/test_track_b_b1.py", "/root/test_track_b_b1.py")
    .add_local_file("tests/test_track_b_b2.py", "/root/test_track_b_b2.py")
)
app = modal.App("deep-face-sr-track-b-b2")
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
    tests_dir = project / "tests"
    tests_dir.mkdir(exist_ok=True)
    shutil.copyfile("/root/test_track_b_b1.py", tests_dir / "test_track_b_b1.py")
    shutil.copyfile("/root/test_track_b_b2.py", tests_dir / "test_track_b_b2.py")
    os.chdir(project)
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return project


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/runs": runs_volume},
)
def prepare_b2_env_and_tests() -> dict:
    import hashlib
    import json
    import subprocess
    import sys
    from pathlib import Path

    runs_volume.reload()
    _extract_code()

    manifest_sha = hashlib.sha256(Path("data/manifest.csv").read_bytes()).hexdigest()
    if manifest_sha != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"Manifest SHA-256 mismatch: {manifest_sha}")

    unit_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "tests/test_track_b_b1.py",
            "tests/test_track_b_b2.py",
            "-v",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    print(unit_proc.stdout)
    print(unit_proc.stderr)

    from tools.b2_zero_shot_val import (
        select_deterministic_val_vis_ids,
        verify_val_only_benchmarks,
    )

    out_dir = Path("/runs") / OUTPUT_RUN
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    (out_dir / "reports/container_unittest_output.txt").write_text(
        unit_proc.stdout + "\n" + unit_proc.stderr,
        encoding="utf-8",
    )

    vis_ids_path = out_dir / "visuals/selected_val_ids.json"
    vis_selection = select_deterministic_val_vis_ids(
        benchmark_json=Path("benchmarks/celebahq_val_256.json"),
        count=2,
        output_json=vis_ids_path,
    )
    bench_verif = verify_val_only_benchmarks(
        Path(B1_BENCHMARKS_ROOT),
        val_benchmark_json=Path("benchmarks/celebahq_val_256.json"),
        expected_count=256,
        workers=4,
    )
    runs_volume.commit()
    return {
        "status": "prepared",
        "vis_selection": vis_selection,
        "benchmarks_verified": {
            "b1_benchmarks_index_sha256": bench_verif["b1_benchmarks_index_sha256"],
            "test_touched": bench_verif["test_touched"],
            "tiers": {k: v["count"] for k, v in bench_verif["tiers"].items()},
        },
    }


def _run_method_impl(method: str) -> dict:
    from pathlib import Path

    runs_volume.reload()
    _extract_code()

    from tools.b2_zero_shot_val import evaluate_method_zero_shot

    ckpt_map = {
        "bicubic": (None, None),
        "sparnet": (Path(SPARNET_CKPT), None),
        "hifacegan": (Path(HIFACE_CKPT), None),
        "psfrgan": (Path(PSFRGAN_CKPT), Path(FPN_CKPT)),
    }
    ckpt_path, fpn_path = ckpt_map[method]
    out_dir = Path("/runs") / OUTPUT_RUN
    res = evaluate_method_zero_shot(
        method=method,
        benchmarks_root=Path(B1_BENCHMARKS_ROOT),
        checkpoint=ckpt_path,
        fpn_checkpoint=fpn_path,
        upstream=None,
        output_dir=out_dir,
        vis_ids_json=out_dir / "visuals/selected_val_ids.json",
        benchmarks_index=Path(B1_BENCHMARKS_ROOT) / "b1_benchmarks_index.json",
        val_benchmark_json=Path("benchmarks/celebahq_val_256.json"),
        expected_count=256,
        workers=2,
        allow_cpu=False,
        untrained_lpips_for_test=False,
        b1_probe_report_path=Path(B1_PROBE_REPORT),
    )
    runs_volume.commit()
    return res


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/runs": runs_volume},
)
def run_b2_t4(method: str) -> dict:
    if method not in ("bicubic", "sparnet", "psfrgan"):
        raise ValueError(f"T4 runner accepts bicubic/sparnet/psfrgan, got {method}")
    return _run_method_impl(method)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/runs": runs_volume},
)
def run_b2_hifacegan_l4() -> dict:
    return _run_method_impl("hifacegan")


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=900,
    volumes={"/runs": runs_volume},
)
def finalize_b2_report() -> dict:
    from pathlib import Path

    runs_volume.reload()
    _extract_code()

    from tools.b2_zero_shot_val import compile_b2_report

    out_dir = Path("/runs") / OUTPUT_RUN
    report = compile_b2_report(
        output_dir=out_dir,
        benchmarks_root=Path(B1_BENCHMARKS_ROOT),
        vis_ids_json=out_dir / "visuals/selected_val_ids.json",
        b1_probe_report_path=Path(B1_PROBE_REPORT),
    )
    assert report["guardrails"]["optimizer_steps"] == 0
    assert report["guardrails"]["long_training_started"] is False
    assert report["guardrails"]["checkpoints_created"] == 0
    assert report["guardrails"]["test_inference"] == 0
    assert report["guardrails"]["test_metrics"] == 0
    assert report["guardrails"]["test_visuals"] == 0
    assert report["expected_count_per_tier"] == 256
    assert report["psfrgan_fpn_verification"]["state_unchanged"] is True
    runs_volume.commit()
    return {k: v for k, v in report.items() if k != "methods"}


@app.local_entrypoint()
def main():
    import json
    from pathlib import Path

    prep = prepare_b2_env_and_tests.remote()
    print("Prepared B2 env & container unit tests:", json.dumps(prep, indent=2), flush=True)

    bicubic_call = run_b2_t4.spawn("bicubic")
    sparnet_call = run_b2_t4.spawn("sparnet")
    psfrgan_call = run_b2_t4.spawn("psfrgan")
    hiface_call = run_b2_hifacegan_l4.spawn()

    bicubic_call.get()
    sparnet_call.get()
    psfrgan_call.get()
    hiface_call.get()

    summary = finalize_b2_report.remote()
    local_out = Path("runs/track_b_b2_v1/reports")
    local_out.mkdir(parents=True, exist_ok=True)
    (local_out / "b2_zero_shot_summary_local.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
