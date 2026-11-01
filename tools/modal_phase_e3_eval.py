"""Evaluate the E3 checkpoint on the full validation split using a Modal A10."""

import hashlib
import json
from pathlib import Path
import time

import modal


app = modal.App("face-sr-phase-e3-eval")
data_volume = modal.Volume.from_name("face-sr-data-v2")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.15.0",
        "torchvision==0.29.2",
        "pillow==13.0.0",
        "pyyaml>=6.0",
        "numpy>=1.22.0",
        "pandas>=1.5.0",
        "tqdm>=4.64.0",
    )
    .env({"PYTHONPATH": "/workspace/face_sr/src:/workspace/face_sr"})
    .workdir("/workspace/face_sr")
    .add_local_dir("src", remote_path="/workspace/face_sr/src")
    .add_local_dir("configs", remote_path="/workspace/face_sr/configs")
    .add_local_dir("tools", remote_path="/workspace/face_sr/tools")
)


@app.function(
    image=image,
    gpu="A10",
    cpu=4.0,
    volumes={
        "/workspace/face_sr/data": data_volume,
        "/workspace/face_sr/runs": runs_volume,
    },
    timeout=1800,
)
def evaluate() -> dict:
    import torch

    from tools.evaluate_val_comparison import run_same_split_validation

    runs_volume.reload()
    data_volume.reload()
    root = Path("/workspace/face_sr")
    baseline = root / "data/final_baseline/best.pt"
    swinir = root / "runs/phase_e3_30k/best.pt"
    manifest = root / "data/splits/manifest.csv"
    images = root / "data/CelebAMask-HQ/CelebA-HQ-img"
    for path in (baseline, swinir, manifest, images):
        if not path.exists():
            raise FileNotFoundError(path)

    output = root / "runs/phase_e3_30k/validation_comparison"
    visuals = root / "runs/phase_e3_30k/val_examples"
    start = time.perf_counter()
    summary = run_same_split_validation(
        baseline_ckpt_path=baseline,
        swinir_ckpt_path=swinir,
        images_root=images,
        manifest_path=manifest,
        output_dir=output,
        val_examples_dir=visuals,
        batch_size=16,
        num_workers=4,
        device=torch.device("cuda"),
        mirror_to_pilot=False,
    )
    torch.cuda.synchronize()
    metadata = {
        "checkpoint_step": int(torch.load(swinir, map_location="cpu", weights_only=False)["step"]),
        "checkpoint_sha256": hashlib.sha256(swinir.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "peak_gpu_memory_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "total_wallclock_seconds": round(time.perf_counter() - start, 2),
        "batch_size": 16,
        "test_split_accessed": False,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    runs_volume.commit()
    print(json.dumps(metadata, indent=2))
    return {
        "metadata": metadata,
        "metrics": summary["metrics"],
        "evaluation_wallclock_seconds": summary["evaluation_wallclock_seconds"],
    }


@app.local_entrypoint()
def main():
    print(json.dumps(evaluate.remote(), indent=2))
