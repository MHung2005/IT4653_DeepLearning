"""Run a 200-step real-data pilot/profile gate for PSFRGAN on Modal T4."""

import modal


CODE_ARCHIVE = "artifacts/face_sr_code.zip"
RUN_FOLDER = "deep_learning_face_sr/psfrgan_pilot_v1"
EXPECTED_MASKS_SHA256 = "6f8c10acc8ff77857d52b1bffe8e4a42d48a4f1d7f2442d068b29d2967e486f7"
BENCHMARK_PAIRS_SHA256 = "7179289a3b1b8006aa4b690f1186ffcd935d3f659f4b5b9dce9b0176ff9f36aa"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch==2.6.0", "torchvision==0.21.0",
                    "numpy==1.26.4", "pillow==12.3.0")
    .add_local_file(CODE_ARCHIVE, "/root/face_sr_code.zip")
)
app = modal.App("deep-face-sr-psfrgan-pilot")
data_volume = modal.Volume.from_name("face-sr-data-v2")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")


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
    masks_root = Path("/source/CelebAMask-HQ/labels512")
    if not (source / "0.jpg").is_file() or not (source / "29999.jpg").is_file():
        raise FileNotFoundError(f"Incomplete source image volume: {source}")
    masks_sha = hashlib.sha256((masks_root / "masks.csv").read_bytes()).hexdigest()
    if masks_sha != EXPECTED_MASKS_SHA256:
        raise ValueError(f"Mask manifest checksum differs: {masks_sha}")

    output = Path("/runs") / RUN_FOLDER
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Pilot output already exists: {output}")
    output.mkdir(parents=True)

    def run(*arguments: str) -> None:
        print("RUN", " ".join(arguments), flush=True)
        subprocess.run([sys.executable, "-m", *arguments], check=True)

    fpn_output = output / "fpn"
    gen_output = output / "psfrgan"
    benchmark = Path("/tmp/benchmark_val256")
    eval_csv = output / "psfrgan_pilot_val16.csv"

    try:
        run(
            "tools.train_psfr_parse",
            "--source-root", str(source),
            "--masks-root", str(masks_root),
            "--output", str(fpn_output),
            "--max-steps", "200",
            "--batch-size", "1",
            "--workers", "2",
            "--save-every", "100",
            "--log-every", "50",
        )
        runs_volume.commit()

        run(
            "tools.train_reconstruction",
            "--architecture", "psfrgan",
            "--source-root", str(source),
            "--fpn-checkpoint", str(fpn_output / "latest.pt"),
            "--output", str(gen_output),
            "--max-steps", "200",
            "--batch-size", "1",
            "--workers", "2",
            "--save-every", "100",
            "--log-every", "50",
            "--lr", "1e-4",
            "--grad-clip", "1.0",
            "--amp-init-scale", "1024",
        )
        runs_volume.commit()

        run(
            "tools.build_pairs",
            "--manifest", "data/manifest.csv",
            "--sources", "data/sources.json",
            "--workers", "4",
            "--source-root", f"celebamask_hq={source}",
            "--benchmark", "benchmarks/celebahq_val_256.json",
            "--output-dir", str(benchmark),
        )
        benchmark_sha = hashlib.sha256((benchmark / "pairs.csv").read_bytes()).hexdigest()
        if benchmark_sha != BENCHMARK_PAIRS_SHA256:
            raise ValueError(f"Modal benchmark differs from local frozen set: {benchmark_sha}")

        run(
            "tools.evaluate",
            "--pairs", str(benchmark),
            "--method", "psfrgan",
            "--checkpoint", str(gen_output / "latest.pt"),
            "--upstream", "external/PSFRGAN",
            "--max-samples", "16",
            "--output", str(eval_csv),
            "--samples-dir", str(gen_output / "samples_pilot"),
        )

        fpn_logs = [
            json.loads(line)
            for line in (fpn_output / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        gen_logs = [
            json.loads(line)
            for line in (gen_output / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        eval_summary = json.loads(eval_csv.with_suffix(".json").read_text(encoding="utf-8"))
        info = {
            "output": str(output),
            "gpu": "T4",
            "status": "pilot",
            "masks_manifest_sha256": masks_sha,
            "benchmark_pairs_sha256": benchmark_sha,
            "fpn_logs": fpn_logs,
            "psfrgan_logs": gen_logs,
            "eval_val16": eval_summary,
        }
        (output / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        runs_volume.commit()
        return info
    finally:
        runs_volume.commit()


@app.local_entrypoint()
def main():
    import json
    from pathlib import Path

    result = pilot.remote()
    Path("runs/modal_psfrgan_pilot_info.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
