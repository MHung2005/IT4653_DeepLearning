"""Run the frozen Phase E4b test evaluation once on a Modal A10."""

import json
from pathlib import Path
import time

import modal


app = modal.App("face-sr-phase-e4b-test")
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
    .add_local_file(
        "runs/final_attention/best.pt",
        remote_path="/workspace/face_sr/checkpoints/final_attention.pt",
    )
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

    from tools.evaluate_phase_e4b import run_final_test

    runs_volume.reload()
    data_volume.reload()
    root = Path("/workspace/face_sr")
    output = root / "runs/phase_e4b_test"
    if (output / "summary.json").exists():
        raise FileExistsError("Final test result exists on volume; refusing a second evaluation")

    started = time.perf_counter()
    summary = run_final_test(
        baseline_checkpoint=root / "data/final_baseline/best.pt",
        attention_checkpoint=root / "checkpoints/final_attention.pt",
        swinir_checkpoint=root / "runs/phase_e3_30k/best.pt",
        manifest_path=root / "data/splits/manifest.csv",
        images_root=root / "data/CelebAMask-HQ/CelebA-HQ-img",
        output_dir=output,
        device=torch.device("cuda"),
        batch_size=16,
    )
    torch.cuda.synchronize()
    runtime = {
        "gpu": torch.cuda.get_device_name(),
        "peak_gpu_memory_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "total_wallclock_seconds": round(time.perf_counter() - started, 2),
    }
    (output / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    runs_volume.commit()
    print(json.dumps(runtime, indent=2), flush=True)
    return {"means": summary["means"], "comparisons": summary["comparisons"], "runtime": runtime}


@app.local_entrypoint()
def main():
    print(json.dumps(evaluate.remote(), indent=2))
