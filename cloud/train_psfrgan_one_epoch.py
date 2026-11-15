"""Resume the verified PSFRGAN generator to 25k steps (about one epoch)."""

import modal


CODE_ARCHIVE = "artifacts/face_sr_code.zip"
RUN_FOLDER = "deep_learning_face_sr/psfrgan_gate_v1"
REFERENCE_RUN = "deep_learning_face_sr/celebahq_l1_pilot_v2"
HIFACE_RUN = "deep_learning_face_sr/hifacegan_stable_gate_v2"
TARGET_STEPS = 25_000
FPN_STEPS = 10_000
BENCHMARK_PAIRS_SHA256 = "7179289a3b1b8006aa4b690f1186ffcd935d3f659f4b5b9dce9b0176ff9f36aa"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch==2.6.0", "torchvision==0.21.0",
                    "numpy==1.26.4", "pillow==12.3.0")
    .add_local_file(CODE_ARCHIVE, "/root/face_sr_code.zip")
)
app = modal.App("deep-face-sr-psfrgan-one-epoch")
data_volume = modal.Volume.from_name("face-sr-data-v2")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=5400,
    volumes={
        "/source": data_volume.with_mount_options(read_only=True),
        "/runs": runs_volume,
    },
)
def train_one_epoch() -> dict:
    import hashlib
    import json
    import os
    import shutil
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    project = Path("/root/face_sr_project")
    project.mkdir(exist_ok=True)
    with zipfile.ZipFile("/root/face_sr_code.zip") as archive:
        archive.extractall(project)
    os.chdir(project)

    source = Path("/source/CelebAMask-HQ/CelebA-HQ-img")
    output = Path("/runs") / RUN_FOLDER
    fpn_checkpoint = output / "fpn/latest.pt"
    generator_output = output / "psfrgan"
    generator_checkpoint = generator_output / "latest.pt"
    completed = output / "comparison_4models_step25000.json"
    if completed.is_file() and (output / "run_info_step25000.json").is_file():
        return {"output": str(output),
                "comparison": json.loads(completed.read_text(encoding="utf-8"))}
    for required in (fpn_checkpoint, generator_checkpoint, output / "comparison_4models.json"):
        if not required.is_file():
            raise FileNotFoundError(f"Verified 10k gate artifact is missing: {required}")

    def run(*arguments: str) -> None:
        print("RUN", " ".join(arguments), flush=True)
        subprocess.run([sys.executable, "-m", *arguments], check=True)

    try:
        milestone = generator_output / "step010000.pt"
        if not milestone.is_file():
            shutil.copyfile(generator_checkpoint, milestone)
            runs_volume.commit()

        run(
            "tools.train_reconstruction",
            "--architecture", "psfrgan",
            "--source-root", str(source),
            "--upstream", "external/PSFRGAN",
            "--fpn-checkpoint", str(fpn_checkpoint),
            "--output", str(generator_output),
            "--max-steps", str(TARGET_STEPS),
            "--batch-size", "1",
            "--workers", "2",
            "--save-every", "500",
            "--log-every", "500",
            "--lr", "1e-4",
            "--grad-clip", "1.0",
            "--amp-init-scale", "1024",
            "--resume",
        )
        runs_volume.commit()

        benchmark = Path("/tmp/benchmark_val256")
        run(
            "tools.build_pairs",
            "--manifest", "data/manifest.csv",
            "--sources", "data/sources.json",
            "--workers", "4",
            "--source-root", f"celebamask_hq={source}",
            "--benchmark", "benchmarks/celebahq_val_256.json",
            "--output-dir", str(benchmark),
        )
        actual_sha = hashlib.sha256((benchmark / "pairs.csv").read_bytes()).hexdigest()
        if actual_sha != BENCHMARK_PAIRS_SHA256:
            raise ValueError(f"Benchmark differs from frozen validation set: {actual_sha}")

        result_csv = output / "psfrgan_step25000_val256.csv"
        run(
            "tools.evaluate",
            "--pairs", str(benchmark),
            "--method", "psfrgan",
            "--checkpoint", str(generator_checkpoint),
            "--upstream", "external/PSFRGAN",
            "--output", str(result_csv),
            "--samples-dir", str(generator_output / "samples_step25000"),
        )
        runs_volume.commit()

        reference = Path("/runs") / REFERENCE_RUN
        hiface = Path("/runs") / HIFACE_RUN
        run(
            "tools.compare_results",
            "--bicubic", str(reference / "bicubic_val256.csv"),
            "--sparnet", str(reference / "sparnet_step25000_val256.csv"),
            "--hifacegan", str(hiface / "hifacegan_step10000_val256.csv"),
            "--psfrgan", str(result_csv),
            "--output", str(completed),
        )
        summary = json.loads(completed.read_text(encoding="utf-8"))
        (output / "run_info_step25000.json").write_text(
            json.dumps({
                "benchmark_pairs_sha256": actual_sha,
                "fpn_steps": FPN_STEPS,
                "fpn_frozen_during_generator_training": True,
                "psfrgan_steps": TARGET_STEPS,
                "train_rows": 24_183,
                "approximate_generator_epochs": TARGET_STEPS / 24_183,
                "psfrgan_lr": 1e-4,
                "grad_clip": 1.0,
                "batch_size": 1,
                "gpu": "T4",
                "status": "one_epoch_reconstruction_stage_complete",
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        runs_volume.commit()
        return {"output": str(output), "comparison": summary}
    finally:
        runs_volume.commit()

