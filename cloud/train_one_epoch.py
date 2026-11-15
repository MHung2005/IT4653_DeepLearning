"""Resume both CelebA-HQ L1 models through 25,000 steps (about one epoch)."""

import modal


CODE_ARCHIVE = "artifacts/face_sr_code.zip"
RUN_FOLDER = "deep_learning_face_sr/celebahq_l1_pilot_v2"
TARGET_STEPS = 25_000
BENCHMARK_PAIRS_SHA256 = "7179289a3b1b8006aa4b690f1186ffcd935d3f659f4b5b9dce9b0176ff9f36aa"

image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.6.0", "torchvision==0.21.0",
                         "numpy==1.26.4", "pillow==12.3.0")
         .add_local_file(CODE_ARCHIVE, "/root/face_sr_code.zip"))
app = modal.App("deep-face-sr-celebahq-one-epoch")
data_volume = modal.Volume.from_name("face-sr-data-v2")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")


@app.function(image=image, gpu="T4", cpu=4, memory=16384, timeout=21600,
              volumes={"/source": data_volume.with_mount_options(read_only=True),
                       "/runs": runs_volume})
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
    if not (output / "comparison_step5000.json").is_file():
        raise FileNotFoundError("Verified 5,000-step comparison is missing")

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

    for architecture, name, upstream, extra in (
        ("sparnet", "sparnet", "external/Face-SPARNet",
         ("--max-ch", "128", "--res-depth", "10")),
        ("hifacegan", "hifacegan", "external/Face-Renovation",
         ("--ngf", "48")),
    ):
        model_output = output / name
        milestone = model_output / "step005000.pt"
        if not milestone.exists():
            shutil.copyfile(model_output / "latest.pt", milestone)
            runs_volume.commit()
        run("tools.train_reconstruction", "--architecture", architecture,
            "--source-root", str(source), "--upstream", upstream,
            "--output", str(model_output), "--max-steps", str(TARGET_STEPS),
            "--batch-size", "1", "--workers", "2", "--save-every", "500",
            "--log-every", "500", "--resume", *extra)
        runs_volume.commit()
        run("tools.evaluate", "--pairs", str(benchmark), "--method", name,
            "--checkpoint", str(model_output / "latest.pt"),
            "--upstream", upstream,
            "--output", str(output / f"{name}_step25000_val256.csv"),
            "--samples-dir", str(model_output / "samples_step25000"))
        runs_volume.commit()

    run("tools.compare_results", "--bicubic", str(output / "bicubic_val256.csv"),
        "--sparnet", str(output / "sparnet_step25000_val256.csv"),
        "--hifacegan", str(output / "hifacegan_step25000_val256.csv"),
        "--output", str(output / "comparison_step25000.json"))
    summary = json.loads((output / "comparison_step25000.json").read_text())
    (output / "run_info_step25000.json").write_text(json.dumps({
        "benchmark_pairs_sha256": actual,
        "train_steps_each": TARGET_STEPS,
        "train_rows": 24_183,
        "approximate_epochs": TARGET_STEPS / 24_183,
        "gpu": "T4",
        "batch_size": 1,
        "loss": "L1",
        "status": "one_epoch_reconstruction_stage",
    }, indent=2) + "\n")
    runs_volume.commit()
    return {"output": str(output), "comparison": summary}


