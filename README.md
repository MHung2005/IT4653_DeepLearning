# Face-SR: Design and Evaluation of a Lightweight Spatial-Attention Network for Face Super-Resolution

Master Plan: [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) (v1.2 source of truth).

## Overview
This repository implements a reproducible 4x Face Super-Resolution (Face SR) system targeting aligned face images (RGB 64×64 → RGB 256×256).

### Scope and Constraints
- **Core scope:** CNN architectures trained from scratch with PyTorch. No diffusion, GAN, Stable Diffusion, or LoRA.
- **Task:** 4x aligned face SR: RGB LR 64×64 → RGB SR 256×256. Face detection and alignment are assumed upstream and outside core scope.
- **Current Milestone:** Phase 0–3 implementation: deterministic synthetic vertical slice, reproducible pipeline, ResidualSmall architecture, and smoke run.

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

## Dataset Instructions
CelebAMask-HQ dataset images and masks are non-commercial and must not be committed to Git. See [LICENSE_AND_DATA.md](LICENSE_AND_DATA.md) for data acquisition and setup details.

