# FACE-SR PROJECT — MASTER CODING PLAN FOR AN AI CODING AGENT

Version: 1.2 (reviewed + vertical-slice and reproducibility clarifications) | Language: Vietnamese with English technical keywords  
Project: **Design and Evaluation of a Lightweight Spatial-Attention Network for Face Super-Resolution**  
Context: 4-person deep learning course project; free Colab/Kaggle + access to one NVIDIA H100.  
**Status:** This document is an implementation specification, NOT a claim that code, training, or evaluation has already been completed.

---

## 0. Agent operating contract — read this first

You are a software/research engineering agent implementing a **reproducible Face Super-Resolution (Face SR)** experiment from an empty repository. Implement the project in small, verifiable phases. Do not respond with a single large batch of untested code. After each phase, run the prescribed tests, report the precise files changed and commands executed, and state unresolved blockers.

**Hard constraints**

1. **No diffusion, GAN, Stable Diffusion, or LoRA in the core scope.** Train lightweight CNN models from scratch using PyTorch.
2. The task is **4x aligned face SR: RGB LR 64×64 → RGB SR 256×256**. Face detection/alignment is outside scope; do not silently add it to the core inference path.
3. The experimental comparison is **spatial attention vs. no spatial attention**. At minimum implement `ResidualSmall`, `ResidualMatched`, and `FaceAttnSR`. Bicubic is a zero-training baseline. ESPCN is a lower-priority but desirable additional learned baseline.
4. `ResidualMatched` must be as close as practical to `FaceAttnSR` in number of trainable parameters (target tolerance ≤5%, otherwise transparently report the best achieved match and sensitivity). Report MACs and latency separately; matched parameters do NOT guarantee matched compute.
5. Use the **same source dataset, LR generation, train/val/test IDs, seed policy, effective batch size, optimizer-step count, checkpoint-selection rule and measurement code** for learned models. This is a **step-matched and parameter-aware comparison, NOT a compute-matched or GPU-hour-matched comparison**. Report actual wall-clock training time, GPU-hours and throughput separately. Make exceptions explicit; never tune on test data.
6. **CelebAMask-HQ provides real high-resolution images; low-resolution inputs are synthetically generated**. Do not claim to have real captured paired LR–HR images.
7. Never fabricate downloaded data, training curves, quality metrics, trained checkpoints, successful tests, references, or output files. When data, CUDA, model weights, or internet are unavailable: implement testable code using synthetic fixture images and clearly label the unexecuted steps.
8. Respect CelebAMask-HQ non-commercial/research-only dataset rules. Never commit or redistribute dataset images, masks, derived dataset or recognition model weights. Include appropriate `.gitignore` and instructions for users to obtain data themselves.
9. `FaceAttnSR` is a simplified **course-project architecture inspired by the spatial-attention idea of SPARNet**, not an official SPARNet variant, not a paper reproduction, and not a claim of novel research contribution.
10. Use a readable modular repo, config-driven experiments, reproducible seeds, automated tests, documented commands, CSV/JSON results, and a working `README.md`. **Target ≤2,000,000 trainable parameters for `FaceAttnSR`**; measure actual count and, if exceeded, report it and avoid unsupported claims of being lightweight.

**Priorities:** scientific correctness > **minimal working vertical slice** > ablation integrity > reproducible final metrics > runtime optimization > demo/UI > optional extensions. Avoid feature creep. Commit this file as `IMPLEMENTATION_PLAN.md` in the repository root; it is the source of truth tied to the code revision.

**First mandatory vertical slice (finish before implementing attention variants or the full research infrastructure):**

```text
8 locally generated **deterministic structured RGB fixture images** (fixed seed; no white noise)
→ Track A LR–HR pairs (64×64 → 256×256)
→ ResidualSmall
→ L1 train for a short smoke/overfit run
→ save checkpoint → reload checkpoint
→ PSNR evaluation on fixture samples
```

The images are **test fixtures**, never CelebAMask-HQ or benchmark results. Include horizontal/vertical gradients, low-frequency checkerboard, colored rectangles, circles, diagonal lines, smooth color fields and a simple mixed-shape pattern; use fixed parameters/seed and avoid pure random white-noise images. Verify data shapes, decreasing training loss, prediction reload equivalence and a reproducible PSNR implementation. **No requirement to outperform Bicubic or reach a fixed PSNR threshold on this fixture.** Keep the full 50–200-step overfit check in the explicit integration smoke command, NOT the default `pytest -q` test suite. Do **not** build `FaceAttnSR` / `ResidualMatched`, LPIPS, ArcFace, Track B JPEG, MAC profiler, plotting, masks, Gradio, or real-data full training until this vertical slice passes. Phase 0–3 implement the vertical slice incrementally; their later optional refinements must not hold up the gate.

---

## 1. Project goal / scientific hypothesis

**Research Question (RQ1):** Under the same train/test data and approximately matched trainable parameter count, does spatial attention improve the reconstruction quality of a lightweight residual CNN for aligned face 4x super-resolution?

**Hypothesis:** Spatial attention may improve reconstruction of perceptually important facial structure. This is a hypothesis to **test**, not a promised improvement. Visualize attention maps, but do not assume they automatically correspond to eyes, nose or mouth.

**Secondary question (optional RQ2):** Does region-weighted L1 reconstruction using CelebAMask-HQ facial parsing masks improve region-specific PSNR at a cost to full-image PSNR or latency?

**Exact operational setup:**

- HR: RGB aligned cropped face, resolution `256×256`, normalized to `[0, 1]`.
- LR: RGB `64×64` created deterministically from HR with explicitly configured antialiased bicubic resize.
- Model output: `B×3×256×256`, same value convention as HR. During evaluation clamp final predictions to `[0,1]`; do not clamp during training unless experimentally justified/documented.
- Main supervision: L1 distance between SR and HR. Train from scratch.
- Primary benchmark Track A: classical bicubic 4x degradation, **in-distribution**.
- Secondary benchmark Track B: fixed synthetic blur + downsampling + noise + JPEG, **out-of-degradation-distribution robustness**. Track B does not prove real-world SR performance.
- No real-time requirement beyond reporting measured inference latency.

---

## 2. Source material / attribution

Read these BEFORE finalizing implementation details. Do not copy third-party repository code without checking its license and giving attribution.

1. SPARNet (idea of spatial-attention residual units): https://arxiv.org/abs/2012.01211 ; official code https://github.com/chaofengc/Face-SPARNet
2. EDSR (residual SR principles): https://arxiv.org/abs/1707.02921
3. ESPCN (sub-pixel upsampling baseline): https://arxiv.org/abs/1609.05158
4. CelebAMask-HQ (30k HR face images, 19 mask categories, non-commercial): https://github.com/switchablenorms/CelebAMask-HQ ; https://mmlab.ie.cuhk.edu.hk/projects/CelebA/CelebAMask_HQ.html
5. ArcFace evaluation concept: https://arxiv.org/abs/1801.07698 ; InsightFace code/weights licensing: https://github.com/deepinsight/insightface
6. Metric reference (RGB/Y, border conventions): https://basicsr.readthedocs.io/en/stable/api/basicsr.metrics.psnr_ssim.html

Be transparent about: own network modules vs library functions vs evaluation-only pretrained feature extractors.

---

## 3. Deliverables / definition of success

### Must ship (MVP)

- Modular source repository, environment specification, fixed-seed runnable smoke tests.
- A data manifest + adapter for **user-provided** CelebAMask-HQ image directory, with reproducible LR–HR generation.
- Models: `ResidualSmall`, `ResidualMatched`, `FaceAttnSR`; a common interface; bicubic baseline. Prefer ESPCN if time remains.
- Train/validate/save/resume CLI, checkpoint with experiment metadata.
- Evaluation CLI with **Track A and Track B**, per-image CSV and aggregate JSON/CSV for PSNR, SSIM and LPIPS (**mandatory for final benchmark; may be skipped during offline smoke tests while weights are unavailable**). ArcFace cosine identity similarity is a **desired, non-blocking evaluation extension**: compute only with explicitly permitted model/weights; otherwise record `unavailable` with reason. Never fabricate or silently omit its status.
- Parameter counts, MACs (fixed input 1×3×64×64), and measured latency (same GPU, warmup, synchronization, fixed batch=1, percentile summary).
- Reproducible 3-model attention study and summary plots/tables. Locally generated visual comparisons (LR shown nearest-neighbor for viewing, bicubic, each model, HR) must not be published when they contain CelebAMask-HQ photos or derivatives without redistribution permission.
- `README.md` that can reconstruct datasets and reproduce the commands; no dataset binaries in Git.

### Nice-to-have after MVP

- ESPCN baseline.
- `FaceAttnSRFace` with optional segmentation-mask-weighted L1.
- Attention heatmap visualization and region-specific PSNR; one fixed sample gallery.
- Gradio demo with uploaded 64×64 aligned face, bicubic and FaceAttnSR outputs and save image.
- Multiple independent seeds for the two main models, uncertainty estimates.
- External FFHQ test only if legally obtained, overlaps checked, and preprocessing standardized.

**Failure-safe:** If permitted pretrained ArcFace weights are unobtainable, finish all other metrics and clearly mark `ArcFace: not evaluated (weights/licensing unavailable)`; this must not block MVP. LPIPS pretrained weights may also be unavailable offline: smoke/vertical-slice testing can skip LPIPS with an explicit status, but final benchmark acceptance requires a real, validated LPIPS computation (never substitute fake numbers).

---

## 4. Proposed repository tree

```text
face-sr/
├── IMPLEMENTATION_PLAN.md        # this version-controlled source of truth (v1.2)
├── README.md
├── LICENSE_AND_DATA.md
├── pyproject.toml                # or requirements.txt, versions pinned/recorded
├── .gitignore
├── configs/
│   ├── base.yaml
│   ├── residual_small.yaml
│   ├── residual_matched.yaml
│   ├── face_attn_sr.yaml
│   └── face_attn_sr_face.yaml   # OPTIONAL
├── src/face_sr/
│   ├── __init__.py
│   ├── config.py
│   ├── seed.py
│   ├── data/
│   │   ├── manifest.py
│   │   ├── dataset.py
│   │   ├── degrade.py
│   │   └── masks.py             # OPTIONAL
│   ├── models/
│   │   ├── blocks.py
│   │   ├── residual_sr.py
│   │   ├── face_attn_sr.py
│   │   ├── espcn.py             # OPTIONAL
│   │   └── registry.py
│   ├── losses.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── metrics.py
│   ├── identity.py
│   ├── profiler.py
│   └── visualization.py
├── tools/
│   ├── prepare_manifest.py
│   ├── inspect_data.py
│   ├── smoke_run.py
│   ├── select_param_match.py
│   ├── benchmark_all.py
│   └── plot_results.py
├── tests/
│   ├── conftest.py
│   ├── test_shapes.py
│   ├── test_gradients.py
│   ├── test_degradation.py
│   ├── test_splits.py
│   ├── test_metrics.py
│   ├── test_checkpoint.py
│   ├── test_smoke_train.py
│   └── test_vertical_slice.py   # only fast 1–2-step checks in default pytest; slow tests opt-in
├── demo/app.py                 # OPTIONAL
├── data/                       # gitignored: local inputs/manifest
├── runs/                       # gitignored: checkpoints, tensorboard, csv
├── reports/                    # safe CSV summaries and abstract plots only; no dataset photos
└── local_galleries/             # gitignored: photos/derivatives for local inspection
```

Use an installable Python package with entrypoints (`python -m face_sr.train`, etc.), or consistently documented alternatives. Add basic formatter/linter and `pytest`. **Keep `pytest -q` fast:** unit tests use at most 1–2 optimizer steps. Mark any longer integration/overfit tests `@pytest.mark.slow`, exclude them from the default suite (`pytest.ini`/`pyproject.toml` `addopts = -m "not slow"`), and document opt-in `pytest -m slow`. The explicit `tools/smoke_run.py` command runs the longer vertical slice.

---

## 5. Data pipeline — exact behavior

### 5.1. Input data and split manifest

- Expect the user to provide local extracted CelebAMask-HQ images. Support configurable images root, optionally masks root, and mapping/partition file paths. DO NOT assume a Kaggle-specific directory or auto-download without permission.
- Provide `tools/prepare_manifest.py --images-root ... --mapping ... --partition ... --out data/splits/`.
- Prefer mapping CelebA-HQ filenames → original CelebA names via `CelebA-HQ-to-CelebA-mapping.txt` + CelebA original `list_eval_partition.txt`, checking the actual formats instead of assuming row order. The commonly reported train/val/test image counts are `24183 / 2993 / 2824`; **verify real counts against available metadata**, raise a readable error on mismatch, and do not blindly force the counts.
- If official mapping/partition are unavailable, support explicit manually supplied split CSV files; never silently use random split and claim an official split. If identity-disjoint splitting cannot be verified, document that image-level splits may share identities.
- Each manifest row: `image_id,relative_hr_path,split` and optionally `relative_mask_path`, `original_celeba_id`. All paths are **relative to config/CLI `images_root` and `masks_root`**, never absolute machine-specific paths. **Canonical convention:** `images_root` points directly to the directory containing image files (e.g. `/path/to/CelebAMask-HQ/CelebA-HQ-img`); if a file is directly inside it, `relative_hr_path` contains only its filename. Illustrative manifest row: `00001,00001.jpg,train` (verify actual source filenames; never assume zero padding). For nested layouts, paths must reflect only true subdirectories beneath that same root. Compute actual path as `images_root / relative_hr_path`; validate each path exists and resolves within the configured root. Store deterministic sorted order, provenance and checksum/fingerprint.
- Assert `image_id` uniqueness and that **image IDs and relative file paths** are disjoint across train/val/test; optionally audit perceptual near-duplicates. This does **not** prove person-identity disjointness. Claim identity-disjoint splits only if verified from reliable person-identity annotations; otherwise document possible same-person overlap.
- Inspect random samples with HR/LR and (optional) mask overlays before starting a long training run.

### 5.2. HR and LR transformations

- Read source photos with consistent EXIF orientation handling, convert to RGB float tensor `[0,1]`, and resize HR to `256×256` with **`torchvision.transforms.functional.resize(..., interpolation=InterpolationMode.BICUBIC, antialias=True)` (tensor backend)**. Record torchvision and Pillow versions; do not silently switch to Pillow bicubic for any resize stage.
- **Track A:** derive LR `64×64` from the normalized `256×256` HR with the **same shared torchvision tensor bicubic resize, `antialias=True`**. Use this shared function for LR generation, bicubic LR→HR baseline and the model bicubic skip path (same input and device for per-track model/baseline comparisons). Do not mix interpolation implementations across scripts. Unit-test identity of the baseline and skip output for the same LR tensor/device. Set `antialias=True` explicitly and record library versions.
- Train augmentation: **horizontal flip only** on HR, followed by LR derivation; record random seeds. Do not use 90°/180° rotations or other transformations that violate the aligned upright face distribution. Disable random augmentation for validation/test.
- **Track B fixed recipe v1 (final evaluation ONLY):** `256×256 HR → Gaussian blur (σ=1.2) → shared torchvision tensor bicubic downsample ×4 → Gaussian noise (σ=5/255, deterministic per image ID) → Pillow JPEG encode/decode at LR (quality=50)`. Explicitly document JPEG roundtrip uint8 quantization, clipping and RGB conversion. Derive **stable per-image RNG seeds** with SHA-256 of the image ID (plus fixed global seed); **never** use Python built-in `hash(image_id)` because it is process-randomized. Instantiate a local RNG from that seed so worker order/count cannot change the noise. Example: `digest = hashlib.sha256(image_id.encode("utf-8")).digest(); image_seed = int.from_bytes(digest[:8], "little") ^ global_seed`. Use fixed ID-derived seeds; save the recipe/config checksum **before final evaluation**. It is an illustrative synthetic stress test, not a standardized real-world benchmark. **Never use Track B for training, validation, checkpoint selection, hyperparameter selection or tuning the degradation recipe.** All checkpoint selection uses Track A validation. After architecture/config/recipe are locked, run Track B once for final test reporting; never report a “best Track B checkpoint”.
- The bicubic SR comparison is the **LR→HR upsample of the exact LR input of each track**, not a clean HR-derived side channel. **Pillow is used only for JPEG encoding/decoding in Track B; all interpolation uses the shared torchvision tensor backend.**
- Dataset returns `{'lr': float32[3,64,64], 'hr': float32[3,256,256], 'image_id': str, 'mask': optional}`; when `mask` exists, nearest-neighbor resize to 256×256 and validate integer class IDs.
- Save dataset preview and manifest metadata. Never precompute LR with a different method in different experiments.

### 5.3. Face masks (only OPTIONAL RQ2)

- CelebAMask-HQ masks may require merging class-specific annotation files into a single semantic map. Implement this ONLY after inspecting the actual original folder/file format and labels; do not invent class IDs or file layouts.
- Suggested foreground region for optional face-weighted loss: eyes, eyebrows, nose, mouth/lips (define exact merged class set in config). Avoid calling hair or all skin a 'small important feature' without justification.
- If a mask is empty/missing, record a warning and exclude that region metric for the sample; do NOT silently divide by zero, use wrong mask, or use validation/test annotation for training inputs.
- During inference only LR is available. NEVER read HR masks, HR images or HR landmarks in the model forward pass.

---

## 6. Models — precise implementation contracts

All model classes:

```python
model = build_model(config)
y = model(torch.rand(2, 3, 64, 64))
assert y.shape == (2, 3, 256, 256)
```

### 6.1. Shared SR backbone

Recommended **v1 architecture**, do not over-engineer:

```text
Input LR RGB [B,3,64,64]
    -> Conv3x3(3, C=48), padding=1
    -> N=6 residual units (plain or attention variant)
    -> Conv3x3(C,C), long feature skip from shallow features
    -> Conv3x3(C,4C) -> PixelShuffle(2)   [B,C,128,128]
    -> Conv3x3(C,4C) -> PixelShuffle(2)   [B,C,256,256]
    -> Conv3x3(C,3)
    -> add bicubic_upsample(LR, size=256, antialias according to backend)
Output SR [B,3,256,256]
```

The skip path uses ONLY LR. Make the long-skip/reconstruction logic identical between attention and non-attention variants. Document whether residual scaling (e.g. 0.1) is used; use the same scaling across all variants. Avoid batch normalization for consistency with EDSR-inspired SR.

### 6.2. Plain ResidualBlock

```
R(F) = Conv3x3(C,C) -> ReLU -> Conv3x3(C,C)
output = F + residual_scale * R(F)
```

### 6.3. Simplified spatial FaceAttentionUnit (FAU-Lite)

```
R(F) = Conv3x3(C,C) -> ReLU -> Conv3x3(C,C)
A(F) = Sigmoid(Conv3x3(max(8,C//4),1)(ReLU(Conv3x3(C,max(8,C//4))(F))))
output = F + residual_scale * (R(F) * A(F))
```

- `A(F)` shape `[B,1,64,64]` broadcasting over channels. A simple, explicit spatial attention mechanism.
- Not an exact SPARNet implementation. Cite the source of inspiration, note deviations.
- Expose attention maps only via a dedicated optional hook/API for visualization; training forward returns SR tensor normally.
- Unit test both shape and nonzero gradient through attention parameters.

### 6.4. Required variants

1. `ResidualSmall`: above backbone at `C=48`, `N=6`, **plain blocks**.
2. `FaceAttnSR`: same `C=48`, `N=6`, **FAU-Lite blocks**; all other layers and train settings same.
3. `ResidualMatched`: **plain blocks**, `N=6`, choose channel width `C_match` using automated offline search over plausible widths to get within ≤5% of `FaceAttnSR` parameter count if feasible; do not guess widths. Log actual params, delta%, MACs and latency. If exact ±5% not achievable with integer widths, report achieved mismatch and preserve it as a limitation; optional small neutral capacity adjustments must be justified, not secretly change model depth or receptive field.
4. `Bicubic`: same tracked LR input resized back to 256×256; no parameters.
5. `ESPCN` (OPTIONAL): straightforward efficient pixel-shuffle network; avoid claiming paper reproduction unless accurate.

**Why both `ResidualSmall` and `ResidualMatched`?** Small is the architecture-only ablation at fixed base width; matched makes the 'extra parameters caused the gain' alternative less plausible. Report both. `FaceAttnSR` targets ≤2M trainable parameters; if not met, report and reconsider the `lightweight` label rather than asserting it.

---

## 7. Losses and optimizer

**Core:** `loss = mean(abs(sr - hr))`, reduction across batch/channels/spatial dims. `hr` and `sr` share RGB `[0,1]` representation. No identity loss in core training. No GAN/perceptual adversarial optimization.

**Optional face loss:**

```
loss_face = sum( mask[:,None] * abs(sr-hr) ) / (3 * sum(mask) + eps)
loss_total = loss_l1 + lambda_face * loss_face
```

Handle per-image and batch normalization consistently; if zero masks, skip that term for the sample. Masks must be shape-consistent with 256×256 HR. Face loss is a **separate extension**, not to be mixed into the primary attention ablation.

**Starter train config (tunable after pilot, not guaranteed optimal):** Adam `lr=2e-4`, batch size 16 if fits, BF16 autocast on supported GPUs, gradient accumulation if necessary, e.g. 20k–40k *optimizer steps* with checkpointing and validation at fixed intervals. Lock effective batch size, optimizer-step budget and LR scheduler across models for valid comparisons. This controls optimization steps but not total training compute; log wall-clock time, throughput and GPU-hours for every run. Provide `max_steps` rather than ambiguous epochs. Seed(s) fixed and recorded. Restore optimizer/scheduler/scaler/random states on resume where feasible. Explicitly log the selected config and source commit hash.

**Operational procedure (do not confuse fixture results with actual results):**

- First mandatory vertical slice: smoke/overfit on 8 generated fixtures and verify model output, save/reload and PSNR. Only then conduct a small real-data pilot after the user has legally provided data.
- Full runs: only after verifying dataset split, metrics and LR convention; use validation to pick best checkpoints for all models using the **same selection criterion** (e.g. validation PSNR), and report both best-checkpoint step and actual training steps.

---

## 8. Evaluation: reproducibility rules

### 8.1. Mandatory core metrics

- **PSNR**, per image, in dB; compute from clipped SR & HR RGB float `[0,1]` with a fixed **4-pixel HR border crop** on all models and tracks. Do not average image MSE first and then take `log`; compute per-image PSNR then mean. State `RGB, crop=4, data_range=1.0` in each result.
- **SSIM**, RGB, fixed consistent implementation, `data_range=1.0`, same crop=4. Prefer a validated package/reference (BasicSR or scikit-image) and test it on identical images. If using scikit-image HWC specify `channel_axis=-1`.
- **LPIPS**, e.g. the `alex` backbone with real pretrained weights, frozen evaluation only; inputs converted RGB [0,1] → [-1,1]; compute consistently on full uncropped 256×256 images (document that LPIPS uses different crop from PSNR/SSIM). It may be skipped during offline smoke tests (explicit `not_run`), but must be computed for the final benchmark; do not silently use uninitialized weights.
- **Identity consistency (ArcFace cosine; optional, non-blocking)**, evaluation-only: use ONE licensed/permitted fixed pretrained identity encoder (model name, weight checksum and library version). Since faces are **already aligned**, resize SR and HR with **the same fixed, model-specific ArcFace preprocessing** (RGB/BGR, normalization and expected dimensions documented). **Do not estimate a geometric transform from HR**, use an HR-dependent alignment, or invoke a detection/alignment pipeline by default. L2-normalize valid embeddings and compute cosine similarity. Report valid embedding count/failure count and mean/median over valid pairs. This proxy is not proof of identity preservation. When weights or permission are absent, record `ArcFace unavailable` and the reason, never numeric placeholders.
- **Efficiency:** trainable parameters (exact), MACs at `[1,3,64,64]` using the same profiler, and inference latency on declared GPU/CPU with batch 1, `eval()`, `inference_mode`, warmup≥20 and measured≥100 repeated passes, CUDA synchronization if available. Report median and p90 milliseconds plus environment.

### 8.2. Track reports

- Report `Track A` and `Track B` as separate tables and plots. Do not mix their means into one score.
- Save `runs/<id>/eval/<track>/per_image.csv` including image_id, psnr, ssim, lpips, arcface_cosine (nullable), identity_valid, etc.
- Save `summary.json` with mean, std, number of samples and config/seed/checkpoint/hash. Aggregate across SAME test IDs for all models; fail loudly if mismatch.
- Use paired differences (`FaceAttnSR - ResidualMatched`) computed per sample. If resources allow, provide confidence intervals via paired bootstrap or additional seeds; otherwise do not claim statistical significance.
- Generate a **local-only, gitignored** gallery of ≥8 diverse examples using identical image IDs/crops for all model columns, including failures. Do not commit/share photos or HR/LR/SR derivatives from CelebAMask-HQ without explicit redistribution rights. Public `reports/` may contain aggregate/per-image metrics (using nonidentifying IDs) and charts with **no embedded dataset photos**; public sample photos must be group-owned or explicitly licensed for redistribution.
- Attention visualization: inspect trained attention maps from at least early/middle/late units with per-map normalization (document method) and no fabricated face-feature claims.

### 8.3. Sanity and cheating/leakage checks

- Test that a naive bicubic interpolation baseline is identical regardless of which model evaluation command ran.
- Ensure the LR for each test image is generated only from its HR during test data creation; HR never enters model input.
- Ensure `train`, `val`, `test` image IDs are disjoint and no cached augmentations from train leak into test.
- **Only Track A validation** may be used for checkpoint selection or hyperparameter tuning. Track A held-out test and Track B evaluation are both final-reporting-only. Track B parameters/recipe must be locked in version control before inspecting its final metrics.
- All models evaluated with same postprocessing; do not sharpen one model or tune JPEG parameters on test.

---

## 9. Config-first CLI: expected user journeys

Use exactly these or very close well-documented equivalents:

```bash
# 0) place IMPLEMENTATION_PLAN.md at repo root, then install project
pip install -e '.[dev]'

# 1) FIRST: fast default tests, then explicit longer synthetic vertical slice
pytest -q  # fast unit tests: 1–2 optimizer steps per relevant test; slow tests excluded
python tools/smoke_run.py --synthetic --num-images 8 --steps 100 --verify-reload --metric psnr
# optional, explicitly marked slow tests:
pytest -m slow

# 2) ONLY AFTER vertical-slice gate: inspect and prepare real-data manifests
python tools/prepare_manifest.py \
  --images-root /path/to/CelebAMask-HQ/CelebA-HQ-img \
  --mapping /path/to/CelebA-HQ-to-CelebA-mapping.txt \
  --partition /path/to/list_eval_partition.txt \
  --output data/splits
python tools/inspect_data.py --config configs/base.yaml --n 16

# 3) inspect real data and check split integrity
pytest -q

# 4) train ablation on same data with same budget
python -m face_sr.train --config configs/residual_small.yaml
python -m face_sr.train --config configs/residual_matched.yaml
python -m face_sr.train --config configs/face_attn_sr.yaml

# 5) evaluate locked checkpoints on both controlled tracks (Track B final-only)
python -m face_sr.evaluate --config configs/base.yaml \
  --checkpoint runs/<run_id>/best.pt --track A --split test
python -m face_sr.evaluate --config configs/base.yaml \
  --checkpoint runs/<run_id>/best.pt --track B --split test

# 6) aggregate and plot
python tools/benchmark_all.py --runs-dir runs --out reports
python tools/plot_results.py --results reports/summary.csv

# 7) single-image inference (expects already aligned 64x64 face)
python -m face_sr.inference \
  --checkpoint runs/<run_id>/best.pt \
  --input /path/to/lr_face.png --output /path/to/sr_face.png
```

Output command-line `--help` must be correct. If configs are reused in evaluation, checkpoint metadata defines model architecture; check mismatches, never silently instantiate a different variant.

---

## 10. Suggested YAML fields

```yaml
project_name: face_sr_x4
seed: 42
input_size: 64
output_size: 256
scale: 4
data:
  images_root: /USER/SUPPLIED/PATH/TO/CelebA-HQ-img  # directly contains HR image files
  manifests_root: data/splits
  masks_root: null
  hr_resize: torchvision_tensor_bicubic_antialias
  lr_downsample: torchvision_tensor_bicubic_antialias
  bicubic_upsample: torchvision_tensor_bicubic_antialias
  augment_horizontal_flip: true
  augment_rotate_90: false
  track_b:
    recipe_version: v1_locked_final_only
    blur_sigma: 1.2
    noise_sigma_255: 5.0
    jpeg_quality: 50
    jpeg_backend: pillow
    per_image_seed: sha256_image_id_xor_global_seed
    use_for_training: false
    use_for_validation_or_selection: false
model:
  name: face_attn_sr           # residual_small | residual_matched | face_attn_sr
  channels: 48
  num_blocks: 6
  residual_scale: 1.0
  target_max_trainable_parameters: 2000000
train:
  steps: 30000
  batch_size: 16
  optimizer: adam
  lr: 0.0002
  amp: bf16_auto
  val_interval: 1000
  checkpoint_interval: 1000
  num_workers: 4
metrics:
  psnr_ssim_rgb_crop_border: 4
  lpips_net: alex
  arcface_model: null           # set after checking weights/license
profile:
  warmup_iters: 20
  measure_iters: 100
```

Never hardcode private filesystem paths into scripts or commit machine-specific paths. Data roots are CLI/config overrides.

---

## 11. Implementation phases / acceptance gates

Treat each phase as a separately testable merge/checkpoint. Do not skip a failed gate. **For the first coding-agent assignment, scope is Phase 0–3 only; do not implement Phase 4–7 until the vertical slice is demonstrated and the next assignment is given.**

### Phase 0 — Bootstrap repo

**Build:** Minimum Python package, simple validated config, README stub, dataset legal notice, `.gitignore`, seed/environment report, pytest. Avoid full experiment-reporting infrastructure.  
**Gate:** clean install + quick `pytest -q` works (slow-marked tests are excluded by default); no datasets in Git; clear instructions for missing source data. Move directly toward the vertical slice.

### Phase 1 — Data and splits

**Build:** First generate exactly 8 **structured deterministic fixture HR images** (horizontal/vertical gradient, low-frequency checkerboard, colored rectangles, circle, diagonals, smooth color fields and mixed shapes) and **Track A only**; use a fixed seed and avoid pure random noise. Implement minimal Dataset, fixed torchvision resize path and shape/range tests. Then add relative-path manifest generator and official split checks (root points directly to image directory; manifest paths contain only relative filenames/subpaths). Leave Track B, masks and galleries for later.  
**Gate:** 8 fixture patterns generated deterministically; HR/LR shapes and ranges correct; Track A deterministic; fixture splits disjoint; manifest paths round-trip through `images_root` correctly. Real data unavailable is not a failure. When real metadata is provided, verify actual CelebA mapping/counts rather than assuming an official split.

### Phase 2 — Minimal model for vertical slice

**Build:** Implement only `ResidualSmall`, its plain residual blocks, L1 and shared bicubic skip, sufficient to exercise the full forward/backward path. **Do not build attention variants, parameter matching or the MAC profiler yet.**  
**Gate:** `ResidualSmall` outputs `[2,3,256,256]`, backpropagates on L1 and uses only LR for prediction. This deliberately precedes the full attention architecture.

### Phase 3 — Training pipeline and smoke run

**Build:** First complete the **vertical slice**: 8 deterministic structured synthetic fixtures → Track A → `ResidualSmall` → L1 optimizer loop → checkpoint save/load → PSNR evaluation. Keep quick tests at 1–2 optimizer steps in `pytest -q`; the 50–200-step run belongs in `tools/smoke_run.py` or an opt-in `slow` test. After it works, add validation, AMP option, resume and logging; postpone attention variants and galleries to Phase 4.  
**Gate (mandatory before Phase 4):** on 8 synthetic structured samples, training loss decreases meaningfully during an explicit short pilot (e.g., 50–200 steps; verify empirically); checkpoint reload reproduces predictions; restored optimizer/step state does not reset; PSNR runs on valid fixture tensors; CPU smoke mode works. **There is no requirement to beat Bicubic on fixtures and no fixture PSNR target.** **Never present fixture PSNR as real benchmark performance.**

### Phase 4 — Attention variants, metrics + two-track evaluation

**Build in order, only after Phase 3 passes:** **(1) implement FAU-Lite, `FaceAttnSR`, `ResidualMatched` and automated parameter-matching search with gradient/shape tests → (2) independently validate PSNR → (3) SSIM → (4) LPIPS with permitted real weights → (5) parameter/MAC/latency profiler → (6) locked Track B degradation and evaluation-only reporting → (7) ArcFace optional, last.** Add per-image CSV, summary JSON and aggregate plots after accuracy checks. Never make ArcFace licensing/dependency a prerequisite for earlier steps.  
**Gate:** attention weights receive gradients; matched-parameter tolerance or limitation is reported; identical SR/HR yields SSIM≈1 and high/infinite PSNR; corrupted SR worsens metrics; LPIPS final-ready with valid weights; no val/test ID overlap; all model evaluations use identical held-out IDs; Track B recipe saved and locked before final test; ArcFace unavailability explicitly recorded, never faked.

### Phase 5 — Full experiments (when real data/GPU provided)

**Build/run:** pilot with a small real subset, then train `ResidualSmall`, `ResidualMatched`, `FaceAttnSR` with same seed policy and optimization budget, select best checkpoints using **Track A validation only** and evaluate held-out Track A test plus locked Track B final test; do not retune based on either test track.  
**Gate:** reproducible run manifests, final tables with per-image counts, actual training wall-clock time, measured GPU-hours, throughput, inference latency/params/MACs; paired attention-vs-matched comparison and several failures. Explicitly label the experiment **step-matched, parameter-aware, not compute-matched**. **This phase is NOT complete until actual training and evaluation occurred**.

### Phase 6 — Optional extension(s)

**Build/run:** `FaceAttnSRFace` + mask-weighted loss; optionally ESPCN and a lightweight Gradio demo.  
**Gate:** face-loss runs isolate one change at a time; demo works on user-provided aligned 64x64 faces and warns results may hallucinate details; outputs not claimed to recover actual unseen identity details.

### Phase 7 — Handoff / course report

**Build:** README quickstart, dataset license notes, configs and commands, ablation tables, **local-only** photo comparisons, public-safe plots, limitations and contribution inventory, final report slides outline.  
**Gate:** fresh clone with user-provided data/checkpoints can run inference + benchmark; a colleague can reproduce the seed, preprocessing, exact selected checkpoint and metrics; all third-party code/pretrained weights explicitly acknowledged.

---

## 12. Explicit test checklist

- [ ] For all learned models: `B×3×64×64 -> B×3×256×256`, correct dtype/device.
- [ ] All trainable Conv + attention weights receive gradients when used.
- [ ] Parameter search reports actual counts and mismatch percentage, not rounded or guessed.
- [ ] `TrackA(hr)` deterministic and identical for train/val/test at equal input pixels.
- [ ] `TrackB(hr,id,seed)` deterministic across worker counts/order/process sessions using SHA-256 ID-derived per-image seeds (never built-in `hash()`).
- [ ] Same LR image used for model and bicubic on each evaluation sample.
- [ ] All images in each split present; duplicate files or missing HR produce actionable errors. `images_root` points directly to image directory and relative manifest paths resolve correctly; image IDs and file paths are disjoint across splits (not assumed person-disjoint).
- [ ] Checkpoint `save -> load` yields numerically identical inference on fixed input.
- [ ] Resume restores optimizer and step; checkpoints include config, git commit if available, seed and data-manifest checksum.
- [ ] L1 of identical images is 0; PSNR/SSIM sanity checks pass.
- [ ] SSIM and LPIPS input scaling `[0,1]` / `[-1,1]` correct; final LPIPS has actual pretrained weights; ArcFace optional and reported if missing.
- [ ] Output paths and per-image CSV schema stable.
- [ ] Track A and B reports separated; model test IDs identical in aggregate; **Track B never used for train, validation, checkpoint/hyperparameter selection or degradation tuning**.
- [ ] No benchmark claims based on fake fixtures or untrained checkpoints.
- [ ] Final README explicitly notes face crops/alignment requirement, synthetic LR and data/model licenses.
- [ ] Training augmentation is horizontal flip only (no 90° rotations); preprocessing and bicubic comparison share the same torchvision tensor backend.
- [ ] `FaceAttnSR` parameter count is measured against ≤2M target; public Git history excludes dataset pictures, masks, derivatives and third-party pretrained weights.
- [ ] `pytest -q` is fast (1–2 optimization steps at most per unit test); the 50–200-step overfit test is run explicitly via `tools/smoke_run.py` or optional `pytest -m slow`.
- [ ] Fixtures are deterministic structured RGB patterns, not random noise; fixture PSNR never used as a research benchmark.
- [ ] Full comparison is optimizer-step-matched and parameter-aware; report actual training wall time, GPU-hours and throughput; do not call it compute-matched.
- [ ] `IMPLEMENTATION_PLAN.md` is committed at repo root as source of truth, with version recorded in run metadata.
- [ ] Vertical slice passes before full metrics/degradation/demo work begins; record commands, test status, and paths actually created.

---

## 13. Experiment matrix and final reporting

| Run | Architecture | Attention | Face mask loss | Training | Status |
|---|---|---:|---:|---|---|
| B0 | Bicubic | No | No | None | Required |
| B1 | ResidualSmall | No | No | Same steps/batch/seed | Required |
| B2 | ResidualMatched | No | No | Same steps/batch/seed | Required |
| M1 | FaceAttnSR | Yes | No | Same steps/batch/seed | Required |
| M2 | FaceAttnSRFace | Yes | Yes | Same steps/batch/seed | Optional |
| B3 | ESPCN | No | No | Same training protocol if feasible | Optional |

**Final results table for EACH track:** `Model | Params | MACs | PSNR↑ | SSIM↑ | LPIPS↓ | ArcFace cos↑ (valid N, or unavailable with reason) | median ms↓ | p90 ms↓`. **Separate training-efficiency table:** `Model | optimizer_steps | effective_batch | train_wall_time_h | GPU_count/type | GPU_hours | steps_per_second | peak_gpu_memory`. The comparison is **step-matched, parameter-aware, not compute-matched**.

**Comparison narratives:**

- `M1 vs B1`: effect of adding attention to same base width (but different parameter count).
- `M1 vs B2`: attention vs similarly sized plain residual model (the PRIMARY claim).
- `Track A vs Track B`: robustness gap, not real-world guarantee.
- `M2 vs M1`: optional face-weighted loss effect, with per-region comparisons.
- If M1 does not beat B2, report that transparently. Negative ablation results are scientifically useful.

---

## 14. Agent final report template (required at every handoff)

At each phase completion, report (do not interpret unrun code as verified):

```text
Phase:
Implemented (files):
Executed commands:
Tests passed / failed:
Data available? (real / synthetic fixture / unavailable):
CUDA/GPU available? (actual model / memory / observations):
Artifacts created (actual paths):
Open problems / risks:
Next phase:
```

For full experiments, include actual timestamps, device, version, git commit, `IMPLEMENTATION_PLAN.md` version, checkpoint path, optimizer steps, training wall-clock/GPU-hours, validation-selection criterion, and eval split + number of samples. If an external API/download failed, explain precisely and make progress on all offline-testable parts rather than claiming success.

---

## 15. Ready-to-send agent starting instruction

> **Implement Phase 0–3 of the root-level `IMPLEMENTATION_PLAN.md` (version 1.2) as the source of truth. First run quick `pytest -q` tests, then establish the complete 8-image deterministic structured synthetic vertical slice (Track A → ResidualSmall → L1 training → checkpoint save/reload → PSNR) using the explicit `tools/smoke_run.py --synthetic --num-images 8 --steps 100 --verify-reload --metric psnr` command. Do not let default pytest run 100–200 optimizer steps. Do not implement attention models, full metrics, ArcFace, optional masks, Track B JPEG, profiler, plotting, demo or real-data full training before the gate passes. Use shared torchvision tensor bicubic antialias resize, manifests relative to images_root (pointing directly at image files), SHA-256 stable per-image seeds for later Track B, and horizontal flip only. Follow all split/leakage/no-fabricated-results rules; test each phase and report exact commands/files/results and missing dependencies. Do not proceed beyond Phase 3 until its vertical-slice gate has been demonstrated.**

