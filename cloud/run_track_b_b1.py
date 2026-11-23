"""Run Track B Phase B1 (pinned container unit tests, frozen benchmarks, calibration, <=50-step probe, FPN diagnostic)."""

from __future__ import annotations

import modal


CODE_ARCHIVE = "artifacts/face_sr_code.zip"
OUTPUT_RUN = "deep_learning_face_sr/track_b_b1_v1"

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
    )
    .run_commands(
        'python -c "from torchvision.models import vgg19, VGG19_Weights; vgg19(weights=VGG19_Weights.IMAGENET1K_V1)"'
    )
    .add_local_file(CODE_ARCHIVE, "/root/face_sr_code.zip")
    .add_local_file("tests/test_track_b_b1.py", "/root/test_track_b_b1.py")
)
app = modal.App("deep-face-sr-track-b-b1")
data_volume = modal.Volume.from_name("face-sr-data-v2")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")


def _extract_code(project_dir):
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
    os.chdir(project)
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return project


@app.function(
    image=image,
    cpu=8,
    memory=16384,
    timeout=3600,
    volumes={
        "/source": data_volume.with_mount_options(read_only=True),
        "/runs": runs_volume,
    },
)
def prepare_b1_benchmarks_and_tests() -> dict:
    import hashlib
    import json
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    project = _extract_code("/root/face_sr_project")
    manifest_sha = hashlib.sha256(Path("data/manifest.csv").read_bytes()).hexdigest()
    if manifest_sha != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"Manifest SHA-256 mismatch: {manifest_sha}")

    # Run all unit tests inside the pinned container (torch==2.6.0, torchvision==0.21.0, numpy==1.26.4, pillow==12.3.0)
    unit_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "tests/test_track_b_b1.py", "-v"],
        check=True,
        capture_output=True,
        text=True,
    )
    print(unit_proc.stdout)
    print(unit_proc.stderr)

    from tools.build_track_b_pairs import verify_frozen_benchmarks

    source_root = Path("/source/CelebAMask-HQ/CelebA-HQ-img")
    output_root = Path("/runs") / OUTPUT_RUN
    bench_root = output_root / "benchmarks"
    reports_b1_1 = output_root / "reports_b1_1"
    reports_b1_1.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    index_path = bench_root / "b1_benchmarks_index.json"

    if index_path.is_file():
        print("Verifying existing frozen B1 benchmarks on volume (will reuse without regenerating):", index_path)
        verification = verify_frozen_benchmarks(
            bench_root=bench_root,
            manifest=Path("data/manifest.csv"),
            sources=Path("data/sources.json"),
            val_benchmark=Path("benchmarks/celebahq_val_256.json"),
            test_benchmark=Path("benchmarks/celebahq_test_2824.json"),
            workers=8,
        )
        result = json.loads(index_path.read_text(encoding="utf-8"))
        benchmarks_reused = True
    elif bench_root.exists() and any(bench_root.iterdir()):
        raise FileExistsError(
            f"Non-empty benchmark directory {bench_root} has no b1_benchmarks_index.json; refusing to overwrite"
        )
    else:
        # Build fast on local NVMe scratch, then copy atomically onto /runs volume
        tmp_bench = Path("/tmp/track_b_b1_benchmarks")
        if tmp_bench.exists():
            shutil.rmtree(tmp_bench)
        tmp_bench.mkdir(parents=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.build_track_b_pairs",
                "--manifest", "data/manifest.csv",
                "--sources", "data/sources.json",
                "--val-benchmark", "benchmarks/celebahq_val_256.json",
                "--test-benchmark", "benchmarks/celebahq_test_2824.json",
                "--source-root", f"celebamask_hq={source_root}",
                "--output-root", str(tmp_bench),
                "--workers", "8",
            ],
            check=True,
        )
        bench_tmp_dest = output_root / "benchmarks.tmp"
        if bench_tmp_dest.exists():
            shutil.rmtree(bench_tmp_dest)
        if bench_root.exists():
            shutil.rmtree(bench_root)
        shutil.copytree(tmp_bench, bench_tmp_dest)
        bench_tmp_dest.replace(bench_root)
        result = json.loads((bench_root / "b1_benchmarks_index.json").read_text(encoding="utf-8"))
        runs_volume.commit()
        verification = verify_frozen_benchmarks(
            bench_root=bench_root,
            manifest=Path("data/manifest.csv"),
            sources=Path("data/sources.json"),
            val_benchmark=Path("benchmarks/celebahq_val_256.json"),
            test_benchmark=Path("benchmarks/celebahq_test_2824.json"),
            workers=8,
        )
        benchmarks_reused = False

    (reports_b1_1 / "benchmark_verification.json").write_text(
        json.dumps(verification, indent=2) + "\n", encoding="utf-8"
    )
    (reports_b1_1 / "container_unittest_output.txt").write_text(
        unit_proc.stdout + "\n" + unit_proc.stderr, encoding="utf-8"
    )
    runs_volume.commit()
    return {
        "manifest_sha256": manifest_sha,
        "benchmarks_reused": benchmarks_reused,
        "benchmarks_regenerated": not benchmarks_reused,
        "verification": verification,
        "benchmarks": result,
    }


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={
        "/source": data_volume.with_mount_options(read_only=True),
        "/runs": runs_volume,
    },
)
def run_b1_gpu_suite() -> dict:
    import json
    import subprocess
    import sys
    from pathlib import Path

    _extract_code("/root/face_sr_project")
    source_img = Path("/source/CelebAMask-HQ/CelebA-HQ-img")
    masks_root = Path("/source/CelebAMask-HQ/labels512")
    output_root = Path("/runs") / OUTPUT_RUN
    bench_root = output_root / "benchmarks"
    cal_dir = bench_root / "calibration_8"
    if not (cal_dir / "pairs.csv").is_file():
        raise FileNotFoundError(f"calibration_8 missing at {cal_dir}; run prepare_b1_benchmarks_and_tests first")

    reports_dir = output_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    def run(*args: str) -> None:
        print("RUN", " ".join(args), flush=True)
        subprocess.run([sys.executable, "-m", *args], check=True)

    model_specs = (
        ("sparnet", SPARNET_CKPT, None, None),
        ("hifacegan", HIFACE_CKPT, None, None),
        ("psfrgan", PSFRGAN_CKPT, FPN_CKPT, None),
    )

    # 1. Calibration Gate (0 optimizer steps) in isolated subprocess per model
    cal_files: list[Path] = []
    for arch, ckpt, fpn_ckpt, upstream in model_specs:
        out_json = reports_dir / f"cal_{arch}.json"
        cmd = [
            "tools.b1_calibration_and_profile",
            "calibrate",
            "--architecture", arch,
            "--checkpoint", ckpt,
            "--calibration-dir", str(cal_dir),
            "--output", str(out_json),
        ]
        if fpn_ckpt is not None:
            cmd.extend(["--fpn-checkpoint", fpn_ckpt])
        run(*cmd)
        cal_files.append(out_json)

    cal_summary_path = reports_dir / "calibration_summary.json"
    run(
        "tools.b1_calibration_and_profile",
        "summarize-calibration",
        "--inputs", *(str(p) for p in cal_files),
        "--output", str(cal_summary_path),
    )
    cal_summary = json.loads(cal_summary_path.read_text(encoding="utf-8"))
    runs_volume.commit()

    # 2. FPN Diagnostic on the three frozen val256 tiers (strictly val256, never test)
    fpn_diag_path = reports_dir / "fpn_diagnostic_val256.json"
    run(
        "tools.b1_fpn_diagnostic",
        "--fpn-checkpoint", FPN_CKPT,
        "--masks-root", str(masks_root),
        "--manifest", "data/manifest.csv",
        "--val-mild", str(bench_root / "val256_mild"),
        "--val-medium", str(bench_root / "val256_medium"),
        "--val-severe", str(bench_root / "val256_severe"),
        "--output", str(fpn_diag_path),
    )
    fpn_diag = json.loads(fpn_diag_path.read_text(encoding="utf-8"))
    runs_volume.commit()

    # 3. <=50-step Probe per model ONLY if shared lambda intersection exists and no calibration guardrail stopped
    probe_results = {}
    if cal_summary["status"] == "OK_INTERSECTION_FOUND":
        lambda_pcp = cal_summary["lambda_pcp_proposed"]
        for arch, ckpt, fpn_ckpt, upstream in model_specs:
            probe_json = reports_dir / f"probe_{arch}.json"
            cmd = [
                "tools.b1_calibration_and_profile",
                "probe",
                "--architecture", arch,
                "--checkpoint", ckpt,
                "--manifest", "data/manifest.csv",
                "--sources", "data/sources.json",
                "--source-root", str(source_img),
                "--lambda-pcp", repr(float(lambda_pcp)),
                "--max-steps", "50",
                "--workers", "2",
                "--output", str(probe_json),
            ]
            if fpn_ckpt is not None:
                cmd.extend(["--fpn-checkpoint", fpn_ckpt])
            run(*cmd)
            probe_data = json.loads(probe_json.read_text(encoding="utf-8"))
            probe_results[arch] = {k: v for k, v in probe_data.items() if k != "steps"}
        runs_volume.commit()
    else:
        print("Calibration did not yield a feasible shared lambda; skipping 50-step probe:", cal_summary["status"])

    master = {
        "calibration_summary": cal_summary,
        "fpn_diagnostic_val256": {
            "step": fpn_diag["step"],
            "fpn_sha256": fpn_diag["fpn_sha256"],
            "tiers": {
                k: {kk: vv for kk, vv in v.items() if kk != "confusion_matrix"}
                for k, v in fpn_diag["tiers"].items()
            },
        },
        "probes": probe_results,
    }
    (reports_dir / "b1_master_report.json").write_text(
        json.dumps(master, indent=2) + "\n", encoding="utf-8"
    )
    runs_volume.commit()
    return master


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={
        "/runs": runs_volume,
    },
)
def run_b1_1_corrected_calibration(prep_info: dict) -> dict:
    """Run B1.1 correction-only Calibration Gate (independent loads, 0 optimizer steps, no probe, no test eval)."""
    import hashlib
    import json
    import subprocess
    import sys
    from pathlib import Path

    _extract_code("/root/face_sr_project")

    from tools.build_track_b_pairs import (
        CALIBRATION_BASE_SEED,
        select_calibration_8,
        verify_frozen_subset,
    )
    output_root = Path("/runs") / OUTPUT_RUN
    bench_root = output_root / "benchmarks"
    cal_dir = bench_root / "calibration_8"
    index_data = json.loads((bench_root / "b1_benchmarks_index.json").read_text(encoding="utf-8"))
    manifest_sha = hashlib.sha256(Path("data/manifest.csv").read_bytes()).hexdigest()
    cal_spec = select_calibration_8(Path("data/manifest.csv"), Path("data/sources.json"))
    verify_frozen_subset(
        name="calibration_8",
        bench_dir=cal_dir,
        index_entry=index_data["benchmarks"]["calibration_8"],
        expected_count=8,
        expected_splits=["train"],
        expected_manifest_sha=manifest_sha,
        expected_selected_ids=[e["canonical_id"] for e in cal_spec["entries"]],
        expected_tiers=[e["assigned_tier"] for e in cal_spec["entries"]],
        expected_base_seed=CALIBRATION_BASE_SEED,
        workers=4,
    )

    reports_dir = output_root / "reports_b1_1"
    reports_dir.mkdir(parents=True, exist_ok=True)

    def run(*args: str) -> None:
        print("RUN", " ".join(args), flush=True)
        subprocess.run([sys.executable, "-m", *args], check=True)

    model_specs = (
        ("sparnet", SPARNET_CKPT, None, None),
        ("hifacegan", HIFACE_CKPT, None, None),
        ("psfrgan", PSFRGAN_CKPT, FPN_CKPT, None),
    )

    cal_files: list[Path] = []
    for arch, ckpt, fpn_ckpt, upstream in model_specs:
        out_json = reports_dir / f"cal_{arch}.json"
        cmd = [
            "tools.b1_calibration_and_profile",
            "calibrate",
            "--architecture", arch,
            "--checkpoint", ckpt,
            "--calibration-dir", str(cal_dir),
            "--output", str(out_json),
        ]
        if fpn_ckpt is not None:
            cmd.extend(["--fpn-checkpoint", fpn_ckpt])
        run(*cmd)
        cal_data = json.loads(out_json.read_text(encoding="utf-8"))
        if cal_data.get("optimizer_steps") != 0:
            raise AssertionError(f"Expected optimizer_steps=0 for {arch}, got {cal_data.get('optimizer_steps')}")
        if not cal_data.get("initial_state_bit_exact"):
            raise AssertionError(f"Expected initial_state_bit_exact=True for {arch}")
        cal_files.append(out_json)

    cal_summary_path = reports_dir / "calibration_summary.json"
    run(
        "tools.b1_calibration_and_profile",
        "summarize-calibration",
        "--inputs", *(str(p) for p in cal_files),
        "--output", str(cal_summary_path),
    )
    cal_summary = json.loads(cal_summary_path.read_text(encoding="utf-8"))

    # B1.1 correction-only: NEVER run probe or any test evaluation/visual inspection, regardless of intersection.
    report = {
        "phase": "B1.1_correction_only",
        "benchmarks_reused": bool(prep_info.get("benchmarks_reused")),
        "benchmarks_regenerated": bool(prep_info.get("benchmarks_regenerated")),
        "benchmark_verification_verified": bool(prep_info["verification"]["verified"]),
        "b1_benchmarks_index_sha256": prep_info["verification"]["b1_benchmarks_index_sha256"],
        "calibration_summary": cal_summary,
        "optimizer_steps": 0,
        "probe_executed": False,
        "test_metrics": 0,
        "test_visuals": 0,
        "test_inference": 0,
        "test_decoding_note": (
            "Test HR images were automatically decoded offline during frozen benchmark construction "
            "to generate deterministic test_mild, test_medium, and test_severe LR PNGs and SHA-256 manifests; "
            "zero model inference, zero test metrics, zero visual inspection, and zero design decisions used test data."
        ),
    }
    (reports_dir / "b1_1_calibration_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    runs_volume.commit()
    return report


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={
        "/runs": runs_volume,
    },
)
def prepare_b1_2_probe_env() -> dict:
    """B1.2 setup: run container unit tests, verify B1.1 calibrated coefficients, and confirm frozen benchmarks untouched."""
    import hashlib
    import json
    import subprocess
    import sys
    from pathlib import Path

    _extract_code("/root/face_sr_project")
    from tools.b1_calibration_and_profile import load_verified_calibrated_lambda

    manifest_sha = hashlib.sha256(Path("data/manifest.csv").read_bytes()).hexdigest()
    if manifest_sha != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"Manifest SHA-256 mismatch: {manifest_sha}")

    unit_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "tests/test_track_b_b1.py", "-v"],
        check=True,
        capture_output=True,
        text=True,
    )
    print(unit_proc.stdout)
    print(unit_proc.stderr)

    output_root = Path("/runs") / OUTPUT_RUN
    bench_index = output_root / "benchmarks" / "b1_benchmarks_index.json"
    if not bench_index.is_file():
        raise FileNotFoundError(f"Missing frozen benchmark index: {bench_index}")
    index_sha = hashlib.sha256(bench_index.read_bytes()).hexdigest()
    if index_sha != "a433c452e7f7d7b7fbd4bea1285de66026ec61c79957c163a6494a3de7b1b8c4":
        raise ValueError(f"Frozen benchmark index hash changed unexpectedly: {index_sha}")

    cal_summary_path = output_root / "reports_b1_1" / "calibration_summary.json"
    verified_coeffs = {
        arch: load_verified_calibrated_lambda(cal_summary_path, arch)
        for arch in ("sparnet", "hifacegan", "psfrgan")
    }

    reports_b1_2 = output_root / "reports_b1_2"
    reports_b1_2.mkdir(parents=True, exist_ok=True)
    (reports_b1_2 / "container_unittest_output.txt").write_text(
        unit_proc.stdout + "\n" + unit_proc.stderr, encoding="utf-8"
    )
    (reports_b1_2 / "calibrated_coefficients_verified.json").write_text(
        json.dumps(verified_coeffs, indent=2) + "\n", encoding="utf-8"
    )
    runs_volume.commit()
    return {
        "manifest_sha256": manifest_sha,
        "b1_benchmarks_index_sha256": index_sha,
        "frozen_benchmarks_untouched": True,
        "calibrated_coefficients": verified_coeffs,
    }


def _execute_probe_job(arch: str, gpu_tag: str) -> dict:
    import json
    import subprocess
    import sys
    from pathlib import Path

    _extract_code("/root/face_sr_project")
    from tools.b1_calibration_and_profile import load_verified_calibrated_lambda

    model_specs = {
        "sparnet": (SPARNET_CKPT, None, None),
        "hifacegan": (HIFACE_CKPT, None, None),
        "psfrgan": (PSFRGAN_CKPT, FPN_CKPT, None),
    }
    if arch not in model_specs:
        raise ValueError(f"Unsupported architecture: {arch}")
    ckpt, fpn_ckpt, upstream = model_specs[arch]

    source_img = Path("/source/CelebAMask-HQ/CelebA-HQ-img")
    output_root = Path("/runs") / OUTPUT_RUN
    reports_b1_2 = output_root / "reports_b1_2"
    reports_b1_2.mkdir(parents=True, exist_ok=True)
    cal_summary_path = output_root / "reports_b1_1" / "calibration_summary.json"
    cal_verified = load_verified_calibrated_lambda(cal_summary_path, arch)

    probe_json = reports_b1_2 / f"probe_{arch}_{gpu_tag}.json"
    cmd = [
        sys.executable,
        "-m",
        "tools.b1_calibration_and_profile",
        "probe",
        "--architecture", arch,
        "--checkpoint", ckpt,
        "--manifest", "data/manifest.csv",
        "--sources", "data/sources.json",
        "--source-root", str(source_img),
        "--calibration-summary", str(cal_summary_path),
        "--max-steps", "50",
        "--workers", "2",
        "--output", str(probe_json),
    ]
    if fpn_ckpt is not None:
        cmd.extend(["--fpn-checkpoint", fpn_ckpt])

    print(f"RUN [{gpu_tag.upper()}]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    probe_data = json.loads(probe_json.read_text(encoding="utf-8"))

    if abs(float(probe_data["lambda_pcp"]) - cal_verified["lambda_pcp"]) > 1e-12:
        raise AssertionError("Probe lambda_pcp does not match verified calibrated value")
    if probe_data.get("probe_checkpoints_saved") != 0:
        raise AssertionError("Probe must never save checkpoints")
    if probe_data.get("validation_metrics") != 0 or probe_data.get("test_metrics") != 0 or probe_data.get("test_visuals") != 0:
        raise AssertionError("Probe guardrail violated: val/test counts must be 0")
    if arch == "psfrgan" and not probe_data.get("fpn_verification", {}).get("state_unchanged"):
        raise AssertionError("PSFRGAN FPN state was modified during probe")

    runs_volume.commit()
    return {k: v for k, v in probe_data.items() if k != "steps"}


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={
        "/source": data_volume.with_mount_options(read_only=True),
        "/runs": runs_volume,
    },
)
def run_b1_2_probe_t4(arch: str) -> dict:
    return _execute_probe_job(arch, "t4")


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=3600,
    volumes={
        "/source": data_volume.with_mount_options(read_only=True),
        "/runs": runs_volume,
    },
)
def run_b1_2_probe_l4(arch: str) -> dict:
    if arch != "hifacegan":
        raise ValueError("B1.2 L4 fallback is restricted exclusively to hifacegan")
    return _execute_probe_job(arch, "l4")


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={
        "/runs": runs_volume,
    },
)
def finalize_b1_2_report(prep_info: dict, probe_results: dict) -> dict:
    import json
    from pathlib import Path

    output_root = Path("/runs") / OUTPUT_RUN
    reports_b1_2 = output_root / "reports_b1_2"
    ckpt_files = list(reports_b1_2.rglob("*.pt")) + list(reports_b1_2.rglob("*.pth"))
    if ckpt_files:
        raise AssertionError(f"Unexpected probe checkpoint files found: {ckpt_files}")

    report = {
        "phase": "B1.2_probe_only",
        "frozen_benchmarks_untouched": prep_info["frozen_benchmarks_untouched"],
        "b1_benchmarks_index_sha256": prep_info["b1_benchmarks_index_sha256"],
        "loss_coefficient_origin": "model_specific_calibrated_gradient_ratio_0.35",
        "calibrated_not_tuned_on_val_or_test": True,
        "calibrated_coefficients": prep_info["calibrated_coefficients"],
        "probes": probe_results,
        "probe_checkpoints_saved": 0,
        "long_training_started": False,
        "validation_metrics": 0,
        "test_inference": 0,
        "test_metrics": 0,
        "test_visuals": 0,
    }
    (reports_b1_2 / "b1_2_probe_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    runs_volume.commit()
    return report


@app.local_entrypoint()
def main(mode: str = "b1_2"):
    if mode == "b1_2":
        prep = prepare_b1_2_probe_env.remote()
        print("=== B1.2 CONTAINER TESTS & COEFFICIENTS VERIFIED ===")
        sparnet_call = run_b1_2_probe_t4.spawn("sparnet")
        psfrgan_call = run_b1_2_probe_t4.spawn("psfrgan")
        hiface_call = run_b1_2_probe_t4.spawn("hifacegan")

        sparnet_res = sparnet_call.get()
        psfrgan_res = psfrgan_call.get()
        hiface_t4_res = hiface_call.get()

        hiface_l4_res = None
        if hiface_t4_res["status"] in ("HALTED_CUDA_OOM", "HALTED_HIFACE_T4_VRAM_EXCEEDED"):
            print("HiFaceGAN hit T4 OOM or >14.5 GiB guardrail; running HiFaceGAN probe fallback on L4...")
            hiface_l4_res = run_b1_2_probe_l4.remote("hifacegan")

        master = finalize_b1_2_report.remote(
            prep,
            {
                "sparnet_t4": sparnet_res,
                "psfrgan_t4": psfrgan_res,
                "hifacegan_t4": hiface_t4_res,
                "hifacegan_l4": hiface_l4_res,
            },
        )
        print("=== B1.2 PROBE-ONLY COMPLETE (NO LONG TRAIN, NO VAL/TEST EVAL) ===")
        for k, v in master["probes"].items():
            if v is not None:
                print(
                    f"{k}: device={v['device']} status={v['status']} "
                    f"opt_steps={v['optimizer_steps_completed']} skips={v['total_skipped_steps']} "
                    f"peak_vram={v['peak_vram_gb']}GiB steady_mean={v['sec_per_step_mean_steady']}s"
                )
        return

    prep = prepare_b1_benchmarks_and_tests.remote()
    print("=== BENCHMARKS VERIFIED & CONTAINER TESTS PASSED ===")
    print(
        "benchmarks_reused=", prep["benchmarks_reused"],
        "benchmarks_regenerated=", prep["benchmarks_regenerated"],
        "index_sha256=", prep["verification"]["b1_benchmarks_index_sha256"],
    )
    if mode == "b1_1":
        res = run_b1_1_corrected_calibration.remote(prep)
        print("=== B1.1 CORRECTED CALIBRATION COMPLETE (NO PROBE, NO TEST EVAL) ===")
        print("Calibration status:", res["calibration_summary"]["status"])
    elif mode == "b1_full":
        gpu_res = run_b1_gpu_suite.remote()
        print("=== GPU SUITE COMPLETE ===")
        print("Calibration status:", gpu_res["calibration_summary"]["status"])
    else:
        raise ValueError(f"Unknown mode: {mode}")
