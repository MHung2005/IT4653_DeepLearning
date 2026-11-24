# Data and reproduction guide

Everything in the frozen experiment protocol is reproducible from the tracked split metadata, the CelebAMask-HQ source, and pinned code.  This file lists where to put the dataset, how to verify the frozen splits, and how to rebuild generated pairs.

## Dataset source and layout

The only image source used in the protocol is [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ). Download the official dataset archive after reviewing the [CelebAMask-HQ dataset agreement](https://github.com/switchablenorms/CelebAMask-HQ#dataset-agreement), then place it under the default root in `data/sources.json`:

```
data/
├── CelebAMask-HQ/
│   ├── CelebA-HQ-img/                       # 30,000 jpg: 0.jpg ... 29999.jpg
│   └── CelebAMask-HQ-mask-anno/             # component labels used for ParseNet/FPN
```

`data/sources.json` records the default root as `data/CelebAMask-HQ/CelebA-HQ-img`.  The CelebAMask-HQ license is a non-commercial research-use agreement; do not redistribute or publish the image tree.  Other tools accept `--source-root` or a different `data/sources.json`, but the released checkpoints and benchmark hashes assume the default layout and Pillow 12.3.0.

## Frozen split

`data/manifest.csv` is the canonical split:

| Split | Rows |
| --- | ---: |
| train | 24,183 |
| val | 2,993 |
| test | 2,824 |

Verify it against the hash recorded by the official experiments:

```bash
sha256sum data/manifest.csv
# 1b3c0a29d4618dbfa2c603e86f4ab713b64fb29f7679aacd86b270165d83e5c7
```

## Build generated pairs

Train and benchmark pairs are deterministic PNGs built with Pillow bicubic.  Use the locked environment for byte-for-byte hashes:

```bash
# Training pair set (30,000 pairs).
python -m tools.build_pairs \
  --manifest data/manifest.csv --sources data/sources.json \
  --output-dir data/pairs_celebahq_128_512_v1 --workers 4

# Validation benchmark (256 fixed pairs).
python -m tools.build_pairs \
  --manifest data/manifest.csv --sources data/sources.json \
  --benchmark benchmarks/celebahq_val_256.json \
  --output-dir data/benchmarks/celebahq_val_256_pairs --workers 4

# Official Track A test benchmark (2,824 images with Bicubic LR).
python -m tools.build_pairs \
  --manifest data/manifest.csv --sources data/sources.json \
  --benchmark benchmarks/celebahq_test_2824.json \
  --output-dir data/benchmarks/celebahq_test_2824_pairs --workers 4
```

Verify the generated train set against the tracked hash in `data/pairs_celebahq_128_512_v1/pairs.csv`:

```bash
sha256sum data/pairs_celebahq_128_512_v1/pairs.csv data/pairs_celebahq_128_512_v1/recipe.json
```

## Build ParseNet masks

PSFRGAN ParseNet supervision uses 19-class 512×512 label maps generated from CelebAMask-HQ component annotations:

```bash
python -m tools.build_face_masks \
  --manifest data/manifest.csv \
  --annotations data/CelebAMask-HQ/CelebAMask-HQ-mask-anno \
  --output data/celebamaskhq_labels_512 --workers 4
```

Verify against the frozen metadata in `data/celebamaskhq_labels_512/masks.csv` and `recipe.json`:

```bash
sha256sum data/celebamaskhq_labels_512/masks.csv data/celebamaskhq_labels_512/recipe.json
```

## Build Track B calibration/val/test benchmarks

```bash
python -m tools.build_track_b_pairs \
  --manifest data/manifest.csv --sources data/sources.json \
  --val-benchmark benchmarks/celebahq_val_256.json \
  --test-benchmark benchmarks/celebahq_test_2824.json \
  --output-root data/track_b_b1_benchmarks --workers 4
```

## What is tracked vs generated

- **Tracked:** canonical split metadata (`data/manifest.csv`, `data/sources.json`), mask and pair recipes/CSV hashes, benchmark definitions, code, results snapshots, and checkpoint hashes.
- **Not tracked:** all CelebAMask-HQ images, large pair PNG directories, checkpoints (~3.42 GiB required), and images inside figures.
- **Required to regenerate:** CelebAMask-HQ images + component-label annotations, `requirements-lock.txt`, and the tracked metadata above.

The official pair recipe pins HR=512, LR=128, Pillow BICUBIC, RGB PNG.  The result snapshots in `results/` and checkpoint hashes in `checkpoints/manifest.json` are the reproducibility anchor.
