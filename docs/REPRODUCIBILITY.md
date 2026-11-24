# Reproducing the official results

Use the official checkpoints and frozen test IDs to reproduce the Track A and Track B metrics locally. The Modal training and evaluation runners are described in section 6.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

Run the commands from the repository root after cloning. Follow the [checkpoint guide](../checkpoints/README.md) to obtain the weights, then run `python -m tools.fetch_checkpoints --verify-only`.

## 1. Get and verify data

Follow [`docs/DATA.md`](DATA.md).  The tracked frozen split is:

```
data/manifest.csv                         # split, expected sha256 = 1b3c0a29d4618dbfa2c603e86f4ab713b64fb29f7679aacd86b270165d83e5c7
data/sources.json                         # root: data/CelebAMask-HQ/CelebA-HQ-img
data/pairs_celebahq_128_512_v1/{pairs.csv,recipe.json}
data/celebamaskhq_labels_512/{masks.csv,recipe.json}
benchmarks/celebahq_val_256.json          # frozen validation IDs
benchmarks/celebahq_test_2824.json        # frozen test IDs
```

Rebuild the Track A test benchmark if needed:

```bash
python -m tools.build_pairs \
  --manifest data/manifest.csv --sources data/sources.json \
  --benchmark benchmarks/celebahq_test_2824.json \
  --output-dir data/benchmarks/celebahq_test_2824_pairs --workers 4
```

## 2. Quick evaluation path

For Track A, evaluate the official Track A checkpoints on the 2,824-image Bicubic test benchmark.

```bash
for pair in \
  "bicubic" \
  "sparnet runs/checkpoints/track_a/sparnet_25k.pt" \
  "hifacegan runs/checkpoints/track_a/hifacegan_10k.pt" \
  "psfrgan runs/checkpoints/track_a/psfrgan_10k.pt"
do
  set -- $pair
  method=$1
  ckpt=${2:-}
  args=()
  if [ -n "$ckpt" ]; then args=(--checkpoint "$ckpt"); fi
  python -m tools.evaluate \
    --pairs data/benchmarks/celebahq_test_2824_pairs --split test \
    --method "$method" --lpips --workers 4 --output "runs/reproduce_track_a/${method}.csv" "${args[@]}"
done
```

Expected Track A macro mean on the official 2,824 test set:

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Bicubic | 30.98 | 0.8461 | 0.2863 |
| SPARNet-x4 | 29.92 | 0.8220 | 0.2532 |
| HiFaceGAN-x4 | 19.80 | 0.7420 | 0.3223 |
| PSFRGAN-x4 | 32.66 | 0.8780 | 0.1885 |

### Track B on the three degraded test sets

Build the degraded benchmarks with `tools.build_track_b_pairs`. The `test_mild`, `test_medium` and `test_severe` directories contain different LR inputs for the same 2,824 HR IDs. Use the pinned dependencies from `requirements-lock.txt`.

```bash
python -m tools.build_track_b_pairs --output-root data/track_b_b1_benchmarks --workers 4
python -m tools.build_track_b_pairs --output-root data/track_b_b1_benchmarks --workers 4 --verify-only
```

Run the four methods on each tier. The Bicubic baseline upsamples the degraded LR inputs from the same tier.

```bash
(
  set -e
  for tier in mild medium severe; do
    for method in bicubic sparnet hifacegan psfrgan; do
      set --
      if [ "$method" != bicubic ]; then
        set -- --checkpoint "runs/checkpoints/track_b/${method}_best.pt"
      fi
      python -m tools.evaluate \
        --pairs "data/track_b_b1_benchmarks/test_${tier}" --split test \
        --method "$method" --lpips --lpips-net alex --workers 4 \
        --output "runs/reproduce_track_b/${tier}/${method}.csv" "$@"
    done
  done
)
```

For each method, average each metric across the three per-tier JSON summaries with equal weight. Each summary must cover 2,824 images.

```bash
python - <<'PY'
import json
from pathlib import Path
from statistics import mean

root = Path("runs/reproduce_track_b")
print("Method         PSNR     SSIM    LPIPS")
for method in ("bicubic", "sparnet", "hifacegan", "psfrgan"):
    reports = [
        json.loads((root / tier / f"{method}.json").read_text(encoding="utf-8"))
        for tier in ("mild", "medium", "severe")
    ]
    if any(report["count"] != 2824 for report in reports):
        raise ValueError(f"{method}: expected 2,824 images in each test tier")
    psnr, ssim, lpips = (
        mean(report[key] for report in reports)
        for key in ("psnr_rgb_mean", "ssim_rgb_mean", "lpips_mean")
    )
    print(f"{method:10} {psnr:8.2f} {ssim:8.4f} {lpips:8.4f}")
PY
```

Expected Track B macro means across the three tiers:

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Bicubic | 27.75 | 0.7478 | 0.4825 |
| SPARNet-x4 | 28.03 | 0.7639 | 0.3483 |
| HiFaceGAN-x4 | 19.47 | 0.6724 | 0.4447 |
| PSFRGAN-x4 | 29.01 | 0.7872 | 0.2942 |

The reference metrics are recorded in [Track A results](../results/final_test_2824_v1/comparison_test2824.json) and the [Track B final report](../results/track_b_b4_v1/reports/b4_final_test_report.json). Local runs can differ slightly due to floating-point arithmetic. Timing and VRAM depend on the machine. The Modal path runs the original B4 preflight and writes its audit report.

To reproduce the paired bootstrap intervals in Table 4.2, run the comparison on the committed CSVs for each tier.

```bash
for tier in mild medium severe; do
  root=results/track_b_b4_v1
  python -m tools.compare_results \
    --bicubic "$root/bicubic/test_${tier}_bicubic.csv" \
    --sparnet "$root/sparnet/test_${tier}_sparnet.csv" \
    --hifacegan "$root/hifacegan/test_${tier}_hifacegan.csv" \
    --psfrgan "$root/psfrgan/test_${tier}_psfrgan.csv" \
    --repeats 2000 --seed 42 \
    --output "runs/reproduce_track_b/${tier}/bootstrap.json"
done
```

## 3. Smoke checks

```bash
python -m pytest -q tests
python -m tools.package_code
python - <<'PY'
import torch
from face_sr.sparnet import make_sparnet
from face_sr.hifacegan import make_hifacegan
from face_sr.psfrgan import PSFRGANX4, make_psfr_parse, make_psfr_generator

for model in (make_sparnet(), make_hifacegan(), PSFRGANX4(make_psfr_parse(), make_psfr_generator())):
    model.eval()
    print(model(torch.zeros(1, 3, 128, 128)).shape)
PY
```

Expected: SPARNet `[1, 3, 512, 512]`, HiFaceGAN `[1, 3, 512, 512]`, PSFRGAN `[1, 3, 512, 512]`.

## 4. Demo

```bash
python demo/app.py --track track_b --device auto --headless-verify
```

If you do not have a tracked sample, point `--verify-image` to any ≥512 px CelebAMask-HQ source image you downloaded (the experiment used `data/CelebAMask-HQ/CelebA-HQ-img/15535.jpg`).

## 5. Optional: retrain Track A

These commands are equivalent to the project’s Track A training protocol on the frozen metadata:

```bash
# SPARNet-x4-L1
python -m tools.train_reconstruction \
  --architecture sparnet \
  --source-root data/CelebAMask-HQ/CelebA-HQ-img \
  --output runs/reproduce_track_a/sparnet --max-steps 25000 --batch-size 1 \
  --max-ch 128 --res-depth 10 --lr 2e-4 --save-every 5000 --workers 2

# PSFR-FPN-x4 (Train A)
python -m tools.train_psfr_parse \
  --source-root data/CelebAMask-HQ/CelebA-HQ-img \
  --masks-root data/celebamaskhq_labels_512 \
  --output runs/reproduce_track_a/psfr_fpn --max-steps 10000 --lr 2e-4 --workers 2

# PSFRGAN-x4-L1 (Train A)
python -m tools.train_reconstruction \
  --architecture psfrgan \
  --source-root data/CelebAMask-HQ/CelebA-HQ-img \
  --fpn-checkpoint runs/reproduce_track_a/psfr_fpn/latest.pt \
  --output runs/reproduce_track_a/psfrgan --max-steps 10000 --lr 1e-4 \
  --psfr-max-ch 1024 --psfr-norm spectral_norm --workers 2

# HiFaceGAN-x4-L1
python -m tools.train_reconstruction \
  --architecture hifacegan \
  --source-root data/CelebAMask-HQ/CelebA-HQ-img \
  --output runs/reproduce_track_a/hifacegan --max-steps 5000 --batch-size 1 \
  --ngf 48 --lr 2e-4 --save-every 5000 --workers 2
python -m tools.train_reconstruction \
  --architecture hifacegan \
  --source-root data/CelebAMask-HQ/CelebA-HQ-img \
  --output runs/reproduce_track_a/hifacegan_stable \
  --max-steps 10000 --batch-size 1 --ngf 48 --lr 5e-5 --grad-clip 1.0 --workers 2 \
  --init-checkpoint runs/reproduce_track_a/hifacegan/latest.pt
```

The official HiFaceGAN artifact (`hifacegan_10k.pt`) was warmed/stabilized from a step-5000 parent, but that parent was not released as a required Track A checkpoint.  If you need to reproduce its exact initialization hash, reproduce the same pilot stage locally and compare against the `initialization.checkpoint_sha256` recorded in `runs/checkpoints/track_a/hifacegan_10k.pt`.  Otherwise, the released `hifacegan_best.pt` is the official Track B result.

## 6. Optional: retrain Track B

You can run the entire Track B pipeline **locally on one GPU** without a Modal account, or run the archived cloud drivers on your own Modal account.

### 6.1 Full local GPU pipeline (B1 → B2 → B3 → B4, no Modal required)

First build the Track B degraded benchmarks (`calibration_8`, `val256_*`, `test_*`) using `tools.build_track_b_pairs` as shown in Section 2, then run:

```bash
# B1.1 Calibration on calibration_8 (for SPARNet, HiFaceGAN, PSFRGAN)
for pair in \
  "sparnet runs/checkpoints/track_a/sparnet_25k.pt" \
  "hifacegan runs/checkpoints/track_a/hifacegan_10k.pt" \
  "psfrgan runs/checkpoints/track_a/psfrgan_10k.pt"
do
  set -- $pair
  arch=$1; ckpt=$2
  fpn_args=()
  if [ "$arch" = "psfrgan" ]; then fpn_args=(--fpn-checkpoint runs/checkpoints/track_a/psfr_fpn_10k.pt); fi
  python -m tools.b1_calibration_and_profile calibrate \
    --architecture "$arch" --checkpoint "$ckpt" "${fpn_args[@]}" \
    --calibration-dir data/track_b_b1_benchmarks/calibration_8 \
    --output "runs/reproduce_b1/cal_${arch}.json"
done

python -m tools.b1_calibration_and_profile summarize-calibration \
  --inputs runs/reproduce_b1/cal_sparnet.json \
           runs/reproduce_b1/cal_hifacegan.json \
           runs/reproduce_b1/cal_psfrgan.json \
  --output runs/reproduce_b1/calibration_summary.json

# B1.2 Short GPU probe (up to 50 steps) + ParseNet robustness diagnostic
for pair in \
  "sparnet runs/checkpoints/track_a/sparnet_25k.pt" \
  "hifacegan runs/checkpoints/track_a/hifacegan_10k.pt" \
  "psfrgan runs/checkpoints/track_a/psfrgan_10k.pt"
do
  set -- $pair
  arch=$1; ckpt=$2
  fpn_args=()
  if [ "$arch" = "psfrgan" ]; then fpn_args=(--fpn-checkpoint runs/checkpoints/track_a/psfr_fpn_10k.pt); fi
  python -m tools.b1_calibration_and_profile probe \
    --architecture "$arch" --checkpoint "$ckpt" "${fpn_args[@]}" \
    --source-root data/CelebAMask-HQ/CelebA-HQ-img \
    --calibration-summary runs/reproduce_b1/calibration_summary.json \
    --output "runs/reproduce_b1/probe_${arch}.json"
done

python -m tools.b1_fpn_diagnostic \
  --fpn-checkpoint runs/checkpoints/track_a/psfr_fpn_10k.pt \
  --masks-root data/celebamaskhq_labels_512 \
  --val-clean data/benchmarks/celebahq_val_256_pairs \
  --val-mild data/track_b_b1_benchmarks/val256_mild \
  --val-medium data/track_b_b1_benchmarks/val256_medium \
  --val-severe data/track_b_b1_benchmarks/val256_severe \
  --output runs/reproduce_b1/fpn_diagnostic_val256.json

# B2 Zero-shot baseline on val256 (writes runs/reproduce_b2/baseline_val/<method>/step000000_val.json)
python -m tools.b2_zero_shot_val select-vis-ids \
  --val-benchmark-json benchmarks/celebahq_val_256.json \
  --output runs/reproduce_b2/visuals/selected_val_ids.json

for pair in \
  "bicubic" \
  "sparnet runs/checkpoints/track_a/sparnet_25k.pt" \
  "hifacegan runs/checkpoints/track_a/hifacegan_10k.pt" \
  "psfrgan runs/checkpoints/track_a/psfrgan_10k.pt"
do
  set -- $pair
  method=$1; ckpt=${2:-}
  args=()
  if [ -n "$ckpt" ]; then args=(--checkpoint "$ckpt"); fi
  if [ "$method" = "psfrgan" ]; then args+=(--fpn-checkpoint runs/checkpoints/track_a/psfr_fpn_10k.pt); fi
  python -m tools.b2_zero_shot_val eval-method \
    --method "$method" \
    --benchmarks-root data/track_b_b1_benchmarks \
    --vis-ids-json runs/reproduce_b2/visuals/selected_val_ids.json \
    --output-dir runs/reproduce_b2 --workers 2 "${args[@]}"
done

python -m tools.b2_zero_shot_val compile-report \
  --benchmarks-root data/track_b_b1_benchmarks \
  --vis-ids-json runs/reproduce_b2/visuals/selected_val_ids.json \
  --output-dir runs/reproduce_b2

# B3 Fine-tune 25,000 steps per architecture (HiFaceGAN needs ~13.7 GB VRAM; use >=16-24 GB GPU)
for pair in \
  "sparnet runs/checkpoints/track_a/sparnet_25k.pt" \
  "hifacegan runs/checkpoints/track_a/hifacegan_10k.pt" \
  "psfrgan runs/checkpoints/track_a/psfrgan_10k.pt"
do
  set -- $pair
  arch=$1; ckpt=$2
  fpn_args=()
  if [ "$arch" = "psfrgan" ]; then fpn_args=(--fpn-checkpoint runs/checkpoints/track_a/psfr_fpn_10k.pt); fi
  python -m tools.b3_train \
    --architecture "$arch" \
    --checkpoint "$ckpt" "${fpn_args[@]}" \
    --manifest data/manifest.csv --sources data/sources.json \
    --source-root data/CelebAMask-HQ/CelebA-HQ-img \
    --benchmarks-root data/track_b_b1_benchmarks \
    --step0-val-json "runs/reproduce_b2/baseline_val/${arch}/step000000_val.json" \
    --output-dir "runs/reproduce_b3/${arch}" \
    --target-steps 25000 --val-interval 1000 --expected-val-count 256 --workers 2
done
```

Each fine-tune writes `runs/reproduce_b3/<arch>/best.pt`. Evaluate them on `test_mild`, `test_medium`, and `test_severe` using `tools.evaluate` and `tools.compare_results` from Section 2.

### 6.2 Modal cloud path (using your own Modal account)

The scripts in `cloud/` look up two Modal volumes named `face-sr-data-v2` (mounted at `/source`) and `face-sr-runs-v2` (mounted at `/runs`). To run on a fresh Modal workspace:

1. Create both volumes and upload CelebAMask-HQ images + `data/celebamaskhq_labels_512` masks + the Track A checkpoints matching the paths at the top of `cloud/run_track_b_b1.py`:

```bash
modal volume create face-sr-data-v2
modal volume create face-sr-runs-v2
modal volume put face-sr-data-v2 data/CelebAMask-HQ/CelebA-HQ-img /CelebAMask-HQ/CelebA-HQ-img
modal volume put face-sr-data-v2 data/celebamaskhq_labels_512 /CelebAMask-HQ/labels512
modal volume put face-sr-runs-v2 runs/checkpoints/track_a/sparnet_25k.pt /deep_learning_face_sr/celebahq_l1_pilot_v2/sparnet/latest.pt
modal volume put face-sr-runs-v2 runs/checkpoints/track_a/hifacegan_10k.pt /deep_learning_face_sr/hifacegan_stable_gate_v2/hifacegan/latest.pt
modal volume put face-sr-runs-v2 runs/checkpoints/track_a/psfrgan_10k.pt /deep_learning_face_sr/psfrgan_gate_v1/psfrgan/step010000.pt
modal volume put face-sr-runs-v2 runs/checkpoints/track_a/psfr_fpn_10k.pt /deep_learning_face_sr/psfrgan_gate_v1/fpn/latest.pt
```

2. Build the code bundle and invoke the Modal entry points:

```bash
python -m tools.package_code

modal run -m cloud.prepare_degraded_benchmarks::app.main --mode b1_1
modal run -m cloud.prepare_degraded_benchmarks::app.main --mode b1_2
modal run -m cloud.validate_before_finetuning::app.main
modal run -m cloud.finetune_on_degraded_faces::app.main
modal run -m cloud.b4_preflight_lock::app.main
modal run -m cloud.evaluate_degraded_test::app.main
```

The preflight runner reads the selected checkpoints from the Modal volume and writes `runs/track_b_b3_v1/reports/b4_preflight_modal_lock.json` locally. The final evaluation runner reads that file.

### 6.3 Reproduce the HiFaceGAN BatchNorm diagnostic (Table 4.3)

Run the standalone local diagnostic CLI (no Modal required) against `val256_{mild,medium,severe}` to reproduce the *Saved BN*, *Train-BN recalibration* (`bs=4`, 512 train samples), and *Per-image BN* (`bs=1`) comparison:

```bash
python -m tools.diagnose_hifacegan_bn \
  --checkpoint runs/checkpoints/track_b/hifacegan_best.pt \
  --track-a-checkpoint runs/checkpoints/track_a/hifacegan_10k.pt \
  --benchmarks-root data/track_b_b1_benchmarks \
  --run-recal \
  --source-root data/CelebAMask-HQ/CelebA-HQ-img \
  --recal-output runs/checkpoints/track_b/hifacegan_25k_bn_recal.pt \
  --lpips \
  --output runs/reproduce_bn_diag/hifacegan_bn_modes_report.json
```

Pass `--skip-val-eval` alongside `--run-recal` if you only want to generate `runs/checkpoints/track_b/hifacegan_25k_bn_recal.pt` for plotting Figure 4.5.

## 7. Verify checkpoints

```bash
python -m tools.fetch_checkpoints --verify-only
python -m tools.fetch_checkpoints --verify-only --files track_a/sparnet_25k.pt track_b/psfrgan_best.pt
sha256sum data/manifest.csv                         # 1b3c0a29...
sha256sum runs/checkpoints/track_a/sparnet_25k.pt   # from checkpoints/manifest.json
```

Use `requirements-lock.txt` (Python 3.11) for the closest reproduction of the official Pair/CVE metrics; `requirements.txt` is the lighter install for local development.

## 8. Where results are published

- `results/` contains the tracked small reports, CSV summaries, validation logs, and B4 reports.
- `checkpoints/manifest.json` + `checkpoints/README.md` define the release assets and hashes.
- `docs/DATA.md` defines the frozen data recipe.
- `THIRD_PARTY_NOTICES.md` defines vendored provenance.

## 9. Build the report

Build the PDF from the committed LaTeX and figures. Run these commands from the repository root with `latexmk` and Vietnamese LaTeX support installed.

```bash
cd reports
latexmk -pdf -interaction=nonstopmode -halt-on-error IT4653_FaceSR_Report.tex
```

To redraw just the three model architecture diagrams, run `python -m reports.build_model_diagrams` from the repository root.

To regenerate the experimental figures with `reports/build_report_figures.py`, prepare the following inputs:

- **Source images.** Set `CELEBA_REF_IMG_DIR` to the folder containing the CelebAMask-HQ JPEGs. The Track A visual comparisons use IDs `1816`, `9658` and `12754`. [Dataset guide](DATA.md)
- **Track A predictions.** For each of the four methods in section 2, add `--sample-ids benchmarks/celebahq_test_vis_12.json --samples-dir "runs/final_test_2824_v1/samples_12/$method"` to the Track A evaluation command.
- **Track B inputs.** Build the degraded benchmarks from section 2. Place the PNGs for these IDs in `runs/report_samples/<tier>/lr/` and `runs/report_samples/<tier>/hr/`, retaining names such as `celebamask_hq__1816.png`. The generated pairs are inside `<benchmark-root>/<tier>/<split>/`.

  | Benchmark tier | Split | Image IDs |
  | --- | --- | --- |
  | `test_mild` | test | 1816 |
  | `test_medium` | test | 1816, 14754, 15535, 25573 |
  | `test_severe` | test | 17451, 27065 |
  | `val256_medium` | val | 4246, 15585 |

- **Weights.** Import the released checkpoints under `runs/checkpoints/`. The BatchNorm comparison figure also uses `runs/checkpoints/track_b/hifacegan_25k_bn_recal.pt` (either imported as the optional release asset via `--include-optional`, or regenerated locally in ~1 minute via `python -m tools.diagnose_hifacegan_bn --run-recal --skip-val-eval --output runs/reproduce_bn_diag/recal_only.json`). [Checkpoint guide](../checkpoints/README.md) · [Diagnostic report](../results/track_b_hifacegan_bn_diag_v1/hifacegan_bn_diag_report.json)

With these inputs in place, run from the repository root. The script reads the archived numeric results from `results/` and the generated samples from `runs/`.

```bash
FACE_SR_RESULTS_ROOT=results python reports/build_report_figures.py
```

The Gradio screenshot is a separate capture already in `reports/images/`. The compiled report uses it alongside the generated figures.
