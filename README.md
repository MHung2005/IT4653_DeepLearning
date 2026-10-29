# Face-SR: Design and Evaluation of a Lightweight Spatial-Attention Network for Face Super-Resolution

MVP Plan: [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) (v2.0 source of truth).

## Overview
This repository implements a reproducible 4x Face Super-Resolution (Face SR) system targeting aligned face images (RGB 64×64 → RGB 256×256).

### Scope and Constraints
- **Core scope:** CNN architectures trained from scratch with PyTorch. No diffusion, GAN, Stable Diffusion, or LoRA.
- **Task:** 4x aligned face SR: RGB LR 64×64 → RGB SR 256×256. Face detection and alignment are assumed upstream and outside core scope.
- **Current Milestone:** Baseline code and synthetic smoke run are in place. Next: real-data validation, attention ablation, and a working demo, as defined in the MVP plan.

## Setup and Installation

### 1. Environment Activation
Activate your target Python/Conda environment (Python >= 3.10):
```bash
conda activate test_env
```

### 2. Install Package
Install the package in editable mode with development dependencies:
```bash
pip install -e '.[dev]'
```

### 3. Run Fast Test Suite
Run the fast unit test suite (excludes slow integration tests):
```bash
pytest -q
```

### 4. Deterministic Synthetic Vertical Slice Smoke Run
Verify the complete 8-image deterministic structured synthetic vertical slice:
```bash
python tools/smoke_run.py --synthetic --num-images 8 --steps 100 --verify-reload --metric psnr
```

### 5. Milestone A: Train with Validation and Best Checkpoint Selection
Run a short pilot training run with both train and validation loaders, tracking validation PSNR and saving `best.pt`:
```bash
# Synthetic fixture mode:
python -m face_sr.train --config configs/pilot.yaml --synthetic --checkpoint-dir runs/pilot

# Resume from best checkpoint:
python -m face_sr.train --config configs/pilot.yaml --synthetic --checkpoint-dir runs/pilot --resume runs/pilot/best.pt --steps 60
```

### 6. Milestone A: Single Image Inference and Comparison
Run inference using a trained checkpoint on an HR or LR image to generate a side-by-side comparison (`LR | Bicubic | CNN | HR`):
```bash
python -m face_sr.inference --checkpoint runs/pilot/best.pt --input /path/to/image.png --output runs/inference/comparison.png
```

## Dataset Instructions (Real Data Execution)
CelebAMask-HQ dataset images and masks are non-commercial and must not be committed to Git. See [LICENSE_AND_DATA.md](LICENSE_AND_DATA.md) for data acquisition and setup details.

When CelebAMask-HQ images are placed on the machine:
1. Generate the split manifest:
```bash
# Option A: Official CelebA partition (recommended):
python tools/prepare_manifest.py \
  --images-root /path/to/CelebA-HQ-img \
  --mapping /path/to/CelebA-HQ-to-CelebA-mapping.txt \
  --partition /path/to/list_eval_partition.txt \
  --output data/splits

# Option B: Fallback split (when official mapping is unavailable):
# Note: Lệnh này không truyền --mapping và --partition nên sẽ tạo custom image-level 80/10/10 split;
# đây KHÔNG phải official CelebA partition và KHÔNG bảo đảm identity-disjoint giữa các split.
python tools/prepare_manifest.py --images-root /path/to/CelebA-HQ-img --output data/splits
```
2. Configure `data.images_root` in `configs/pilot.yaml` (or pass via config) and run the real-data pilot:
```bash
python -m face_sr.train --config configs/pilot.yaml --checkpoint-dir runs/pilot_real
```

