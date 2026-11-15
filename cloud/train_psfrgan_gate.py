"""Train and evaluate the 10k-step PSFRGAN gate (FPN + SPADE generator) on Modal T4."""

import modal


CODE_ARCHIVE = "artifacts/face_sr_code.zip"
OUTPUT_RUN = "deep_learning_face_sr/psfrgan_gate_v1"
PILOT_V2_RUN = "deep_learning_face_sr/celebahq_l1_pilot_v2"
HIFACE_GATE_RUN = "deep_learning_face_sr/hifacegan_stable_gate_v2"
FPN_TARGET_STEPS = 10_000
GEN_TARGET_STEPS = 10_000
EXPECTED_MASKS_SHA256 = "6f8c10acc8ff77857d52b1bffe8e4a42d48a4f1d7f2442d068b29d2967e486f7"
BENCHMARK_PAIRS_SHA256 = "7179289a3b1b8006aa4b690f1186ffcd935d3f659f4b5b9dce9b0176ff9f36aa"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch==2.6.0", "torchvision==0.21.0",
                    "numpy==1.26.4", "pillow==12.3.0")
    .add_local_file(CODE_ARCHIVE, "/root/face_sr_code.zip")
)
app = modal.App("deep-face-sr-psfrgan-gate")
data_volume = modal.Volume.from_name("face-sr-data-v2")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")


def _evaluate_fpn_val256(project_dir, source_dir, masks_dir, fpn_checkpoint, output_path) -> dict:
    import json
    import torch
    from torch.utils.data import DataLoader, Subset

    from face_sr.masked_source_pairs import MaskedFaceSourcePairs
    from face_sr.psfrgan import make_psfr_parse

    bench = json.loads((project_dir / "benchmarks/celebahq_val_256.json").read_text(encoding="utf-8"))
    target_ids = set(bench["ids"])
    dataset = MaskedFaceSourcePairs(
        project_dir / "data/manifest.csv",
        project_dir / "data/sources.json",
        source_dir,
        masks_dir,
        split="val",
    )
    indices = [
        index for index, row in enumerate(dataset.rows)
        if f'celebamask_hq:{row["image_id"]}' in target_ids
    ]
    if len(indices) != 256:
        raise ValueError(f"Expected 256 validation mask rows, got {len(indices)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(fpn_checkpoint, map_location="cpu", weights_only=False)
    parse_net = make_psfr_parse(project_dir / "external/PSFRGAN")
    parse_net.load_state_dict(ckpt["model_state"])
    parse_net.to(device).eval()

    loader = DataLoader(Subset(dataset, indices), batch_size=1, num_workers=2)
    correct_pixels = 0
    total_pixels = 0
    intersections = [0] * 19
    unions = [0] * 19

    with torch.inference_mode():
        for batch in loader:
            lr = batch["lr"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            logits, _ = parse_net(lr)
            pred = logits.argmax(dim=1)
            correct_pixels += int((pred == mask).sum().item())
            total_pixels += int(mask.numel())
            for cls_id in range(19):
                pred_c = pred == cls_id
                mask_c = mask == cls_id
                intersections[cls_id] += int((pred_c & mask_c).sum().item())
                unions[cls_id] += int((pred_c | mask_c).sum().item())

    per_class_iou = {
        str(cls_id): (intersections[cls_id] / unions[cls_id] if unions[cls_id] > 0 else None)
        for cls_id in range(19)
    }
    present_ious = [value for value in per_class_iou.values() if value is not None]
    summary = {
        "model": "PSFR-FPN-x4",
        "step": ckpt["step"],
        "split": "val",
        "count": len(indices),
        "pixel_accuracy": correct_pixels / total_pixels,
        "mean_iou": sum(present_ious) / len(present_ious),
        "present_classes": len(present_ious),
        "per_class_iou": per_class_iou,
        "checkpoint": str(fpn_checkpoint),
    }
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=10800,
    volumes={
        "/source": data_volume.with_mount_options(read_only=True),
        "/runs": runs_volume,
    },
)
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
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))

    source = Path("/source/CelebAMask-HQ/CelebA-HQ-img")
    masks_root = Path("/source/CelebAMask-HQ/labels512")
    masks_sha = hashlib.sha256((masks_root / "masks.csv").read_bytes()).hexdigest()
    if masks_sha != EXPECTED_MASKS_SHA256:
        raise ValueError(f"Mask manifest checksum differs: {masks_sha}")

    pilot_v2 = Path("/runs") / PILOT_V2_RUN
    hiface_gate = Path("/runs") / HIFACE_GATE_RUN
    bicubic_csv = pilot_v2 / "bicubic_val256.csv"
    sparnet_csv = pilot_v2 / "sparnet_step25000_val256.csv"
    hiface_csv = hiface_gate / "hifacegan_step10000_val256.csv"
    for ref_csv in (bicubic_csv, sparnet_csv, hiface_csv):
        if not ref_csv.is_file():
            raise FileNotFoundError(f"Reference validation CSV missing: {ref_csv}")

    output = Path("/runs") / OUTPUT_RUN
    completed = output / "comparison_4models.json"
    if completed.is_file() and (output / "run_info.json").is_file():
        return {
            "output": str(output),
            "comparison": json.loads(completed.read_text(encoding="utf-8")),
        }

    output.mkdir(parents=True, exist_ok=True)
    fpn_output = output / "fpn"
    gen_output = output / "psfrgan"

    def run(*arguments: str) -> None:
        print("RUN", " ".join(arguments), flush=True)
        subprocess.run([sys.executable, "-m", *arguments], check=True)

    try:
        # Stage 1: Face Parsing Network (10k steps)
        fpn_cmd = [
            "tools.train_psfr_parse",
            "--source-root", str(source),
            "--masks-root", str(masks_root),
            "--output", str(fpn_output),
            "--max-steps", str(FPN_TARGET_STEPS),
            "--batch-size", "1",
            "--workers", "2",
            "--save-every", "250",
            "--log-every", "250",
            "--lr", "2e-4",
            "--grad-clip", "1.0",
            "--amp-init-scale", "1024",
        ]
        if (fpn_output / "latest.pt").is_file():
            fpn_cmd.append("--resume")
        run(*fpn_cmd)
        runs_volume.commit()

        fpn_val_path = output / "fpn_val256.json"
        fpn_val_summary = _evaluate_fpn_val256(
            project, source, masks_root, fpn_output / "latest.pt", fpn_val_path
        )
        print("FPN_VAL256", json.dumps(fpn_val_summary), flush=True)
        runs_volume.commit()

        # Stage 2: PSFRGAN SPADE Generator (10k steps)
        gen_cmd = [
            "tools.train_reconstruction",
            "--architecture", "psfrgan",
            "--source-root", str(source),
            "--upstream", "external/PSFRGAN",
            "--fpn-checkpoint", str(fpn_output / "latest.pt"),
            "--output", str(gen_output),
            "--max-steps", str(GEN_TARGET_STEPS),
            "--batch-size", "1",
            "--workers", "2",
            "--save-every", "250",
            "--log-every", "250",
            "--lr", "1e-4",
            "--grad-clip", "1.0",
            "--amp-init-scale", "1024",
        ]
        if (gen_output / "latest.pt").is_file():
            gen_cmd.append("--resume")
        run(*gen_cmd)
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
        actual = hashlib.sha256((benchmark / "pairs.csv").read_bytes()).hexdigest()
        if actual != BENCHMARK_PAIRS_SHA256:
            raise ValueError(f"Benchmark differs from frozen validation set: {actual}")

        psfr_csv = output / "psfrgan_step10000_val256.csv"
        run(
            "tools.evaluate",
            "--pairs", str(benchmark),
            "--method", "psfrgan",
            "--checkpoint", str(gen_output / "latest.pt"),
            "--upstream", "external/PSFRGAN",
            "--output", str(psfr_csv),
            "--samples-dir", str(gen_output / "samples_step10000"),
        )
        runs_volume.commit()

        run(
            "tools.compare_results",
            "--bicubic", str(bicubic_csv),
            "--sparnet", str(sparnet_csv),
            "--hifacegan", str(hiface_csv),
            "--psfrgan", str(psfr_csv),
            "--output", str(completed),
        )
        summary = json.loads(completed.read_text(encoding="utf-8"))
        (output / "run_info.json").write_text(
            json.dumps(
                {
                    "masks_manifest_sha256": masks_sha,
                    "benchmark_pairs_sha256": actual,
                    "fpn_steps": FPN_TARGET_STEPS,
                    "fpn_lr": 2e-4,
                    "fpn_val256": {
                        "pixel_accuracy": fpn_val_summary["pixel_accuracy"],
                        "mean_iou": fpn_val_summary["mean_iou"],
                    },
                    "psfrgan_steps": GEN_TARGET_STEPS,
                    "psfrgan_lr": 1e-4,
                    "grad_clip": 1.0,
                    "amp_init_scale": 1024,
                    "batch_size": 1,
                    "gpu": "T4",
                    "status": "psfrgan_gate_complete",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        runs_volume.commit()
        return {"output": str(output), "fpn_val256": fpn_val_summary, "comparison": summary}
    finally:
        runs_volume.commit()
