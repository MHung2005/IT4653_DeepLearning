"""Run a bounded CelebA-HQ reconstruction pilot on the existing Modal data volume."""

import modal


CODE_ARCHIVE = "artifacts/face_sr_code.zip"
BENCHMARK_PAIRS_SHA256 = "7179289a3b1b8006aa4b690f1186ffcd935d3f659f4b5b9dce9b0176ff9f36aa"
RUN_FOLDER = "deep_learning_face_sr/celebahq_l1_pilot_v2"

image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.6.0", "torchvision==0.21.0",
                         "numpy==1.26.4", "pillow==12.3.0")
         .add_local_file(CODE_ARCHIVE, "/root/face_sr_code.zip"))
app = modal.App("deep-face-sr-celebahq-pilot")
data_volume = modal.Volume.from_name("face-sr-data-v2")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")


@app.function(image=image, gpu="T4", cpu=4, memory=16384, timeout=3600,
              volumes={"/source": data_volume.with_mount_options(read_only=True),
                       "/runs": runs_volume})
def pilot() -> dict:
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
    if not (source / "0.jpg").is_file() or not (source / "29999.jpg").is_file():
        raise FileNotFoundError(f"Incomplete source image volume: {source}")
    output = Path("/runs") / RUN_FOLDER
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Pilot output already exists: {output}")
    output.mkdir(parents=True)
    benchmark = Path("/tmp/benchmark_val256")

    def run(*arguments: str) -> None:
        print("RUN", " ".join(arguments), flush=True)
        subprocess.run([sys.executable, "-m", *arguments], check=True)

    common = ("tools.build_pairs", "--manifest", "data/manifest.csv",
              "--sources", "data/sources.json", "--workers", "4",
              "--source-root", f"celebamask_hq={source}")
    try:
        run(*common, "--benchmark", "benchmarks/celebahq_val_256.json",
            "--output-dir", str(benchmark))
        actual = hashlib.sha256((benchmark / "pairs.csv").read_bytes()).hexdigest()
        if actual != BENCHMARK_PAIRS_SHA256:
            raise ValueError(f"Modal benchmark differs from local frozen set: {actual}")
        for architecture, name, upstream, extra in (
            ("sparnet", "sparnet", "external/Face-SPARNet",
             ("--max-ch", "128", "--res-depth", "10")),
            ("hifacegan", "hifacegan", "external/Face-Renovation",
             ("--ngf", "48")),
        ):
            model_output = output / name
            run("tools.train_reconstruction", "--architecture", architecture,
                "--source-root", str(source), "--upstream", upstream,
                "--output", str(model_output), "--max-steps", "200",
                "--batch-size", "1", "--workers", "2", "--save-every", "50",
                "--log-every", "20", *extra)
            runs_volume.commit()
            run("tools.evaluate", "--pairs", str(benchmark), "--method", name,
                "--checkpoint", str(model_output / "latest.pt"),
                "--upstream", upstream, "--output", str(output / f"{name}_val256.csv"),
                "--samples-dir", str(model_output / "samples"))
            runs_volume.commit()
        run("tools.evaluate", "--pairs", str(benchmark), "--method", "bicubic",
            "--output", str(output / "bicubic_val256.csv"))
        run("tools.compare_results", "--bicubic", str(output / "bicubic_val256.csv"),
            "--sparnet", str(output / "sparnet_val256.csv"),
            "--hifacegan", str(output / "hifacegan_val256.csv"),
            "--output", str(output / "comparison.json"))
        summary = json.loads((output / "comparison.json").read_text())
        (output / "run_info.json").write_text(json.dumps({
            "benchmark_pairs_sha256": actual,
            "training_mode": "on_the_fly_from_verified_CelebAMask_HQ_volume",
            "models": ["SPARNet-x4-L1", "HiFaceGAN-x4-L1"],
            "train_steps_each": 200, "gpu": "T4", "status": "pilot",
        }, indent=2) + "\n")
        runs_volume.commit()
        return {"output": str(output), "comparison": summary}
    finally:
        runs_volume.commit()


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(pilot.remote(), indent=2))
