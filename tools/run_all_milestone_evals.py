"""Run paired benchmark evaluation for all remaining milestone checkpoints."""

import json
from pathlib import Path
import sys

sys.path.insert(0, ".")
from tools.evaluate_sparnethd_benchmark import run_benchmark_evaluation

checkpoints = [
    ("step_3000", "runs/phase_e4_finetune_5k/checkpoint_step_3000.pt", "finetune_3k"),
    ("step_4000", "runs/phase_e4_finetune_5k/checkpoint_step_4000.pt", "finetune_4k"),
    ("step_5000", "runs/phase_e4_finetune_5k/checkpoint_step_5000.pt", "finetune_5k"),
]

for label, ckpt_path, name in checkpoints:
    out_dir = Path("runs/phase_e4_finetune_5k/benchmark_eval") / label
    print(f"\n>>> Running Benchmark for {name} ({ckpt_path}) -> {out_dir}")
    run_benchmark_evaluation(
        checkpoint_path=ckpt_path,
        baseline_checkpoint_path="runs/phase_e3_30k/best.pt",
        manifest_path="data/splits/manifest.csv",
        images_root="data/CelebAMask-HQ/CelebA-HQ-img",
        benchmark_json_path="data/benchmarks/val_sparnethd_256.json",
        output_dir=out_dir,
        config_path="configs/face_swinir_sparnethd_finetune.yaml",
        baseline_config_path="configs/face_swinir.yaml",
        model_name=name,
        baseline_name="e3",
        weights_mode="ema",
        device_str="cuda",
        num_visual_samples=4,
    )
print("\n>>> All milestone evaluations completed!")
