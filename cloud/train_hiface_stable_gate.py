"""Fine-tune the safe HiFaceGAN step-5k checkpoint through a guarded step-10k gate."""

import modal


CODE_ARCHIVE = "artifacts/face_sr_code.zip"
SOURCE_RUN = "deep_learning_face_sr/celebahq_l1_pilot_v2"
OUTPUT_RUN = "deep_learning_face_sr/hifacegan_stable_gate_v2"
TARGET_STEPS = 10_000
BENCHMARK_PAIRS_SHA256 = "7179289a3b1b8006aa4b690f1186ffcd935d3f659f4b5b9dce9b0176ff9f36aa"

image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.6.0", "torchvision==0.21.0",
                         "numpy==1.26.4", "pillow==12.3.0")
         .add_local_file(CODE_ARCHIVE, "/root/face_sr_code.zip"))
app = modal.App("deep-face-sr-hiface-stable-gate-v2")
data_volume = modal.Volume.from_name("face-sr-data-v2")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")


@app.function(image=image, gpu="T4", cpu=4, memory=16384, timeout=7200,
              volumes={"/source": data_volume.with_mount_options(read_only=True),
                       "/runs": runs_volume})
def train_gate() -> dict:
    import hashlib
    import json
    import os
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
    source_run = Path("/runs") / SOURCE_RUN
    output = Path("/runs") / OUTPUT_RUN
    model_output = output / "hifacegan"
    safe_parent = source_run / "hifacegan/step005000.pt"
    completed = output / "comparison_step10000.json"
    if completed.is_file():
        return {"output": str(output), "comparison": json.loads(completed.read_text())}
    if not safe_parent.is_file():
        raise FileNotFoundError(f"Safe step-5k checkpoint is missing: {safe_parent}")
    output.mkdir(parents=True, exist_ok=True)

    def run(*arguments: str) -> None:
        print("RUN", " ".join(arguments), flush=True)
        subprocess.run([sys.executable, "-m", *arguments], check=True)

    benchmark = Path("/tmp/benchmark_val256")
    run("tools.build_pairs", "--manifest", "data/manifest.csv",
        "--sources", "data/sources.json", "--workers", "4",
        "--source-root", f"celebamask_hq={source}",
        "--benchmark", "benchmarks/celebahq_val_256.json",
        "--output-dir", str(benchmark))
    actual = hashlib.sha256((benchmark / "pairs.csv").read_bytes()).hexdigest()
    if actual != BENCHMARK_PAIRS_SHA256:
        raise ValueError(f"Benchmark differs from frozen validation set: {actual}")

    command = [
        "tools.train_reconstruction", "--architecture", "hifacegan",
        "--source-root", str(source), "--upstream", "external/Face-Renovation",
        "--output", str(model_output), "--max-steps", str(TARGET_STEPS),
        "--batch-size", "1", "--workers", "2", "--save-every", "250",
        "--log-every", "250", "--ngf", "48", "--lr", "5e-5",
        "--grad-clip", "1.0", "--amp-init-scale", "1024",
    ]
    if (model_output / "latest.pt").is_file():
        command.append("--resume")
    else:
        command.extend(("--init-checkpoint", str(safe_parent)))
    run(*command)
    runs_volume.commit()

    result_csv = output / "hifacegan_step10000_val256.csv"
    run("tools.evaluate", "--pairs", str(benchmark), "--method", "hifacegan",
        "--checkpoint", str(model_output / "latest.pt"),
        "--upstream", "external/Face-Renovation", "--output", str(result_csv),
        "--samples-dir", str(model_output / "samples_step10000"))
    runs_volume.commit()
    run("tools.compare_results", "--bicubic", str(source_run / "bicubic_val256.csv"),
        "--sparnet", str(source_run / "sparnet_step25000_val256.csv"),
        "--hifacegan", str(result_csv), "--output", str(completed))
    summary = json.loads(completed.read_text())
    (output / "run_info.json").write_text(json.dumps({
        "benchmark_pairs_sha256": actual,
        "parent_checkpoint": str(safe_parent),
        "parent_step": 5000,
        "target_step": TARGET_STEPS,
        "lr": 5e-5,
        "grad_clip": 1.0,
        "amp_init_scale": 1024,
        "batch_size": 1,
        "gpu": "T4",
        "status": "guarded_stability_gate",
    }, indent=2) + "\n")
    runs_volume.commit()
    return {"output": str(output), "comparison": summary}
