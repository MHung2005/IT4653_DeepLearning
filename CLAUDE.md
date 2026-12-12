# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

IT4653 (SOICT–HUST) course project: ×4 face super-resolution, 64×64 LR crop → 256×256 SR, trained on CelebAMask-HQ. Four methods are compared: Bicubic (non-learned baseline), `ResidualSmall` CNN, `FaceAttnSR` (ResidualSmall + spatial attention), and SwinIR-M ×4 (class `FaceSwinIR` — just SwinIR configured for faces, not a separate published architecture). A "fine-tune 5k" run continues from SwinIR 30k EMA weights on synthetic blur/noise/JPEG LR. Docs, README and the report are in Vietnamese; keep that language when editing them.

## Commands

```bash
python -m pip install -e '.[dev]'          # editable install (package lives in src/face_sr)
python -m pytest -q                        # pytest addopts already apply -m 'not slow'
python -m pytest tests/test_swinir.py::test_name -q   # single test
python -m pytest -m slow                   # run the slow tests (e.g. test_vertical_slice)
git diff --check                           # required pre-commit check (CONTRIBUTING.md)

# Smoke train without the dataset (synthetic fixtures)
python -m face_sr.train --config configs/face_swinir_tiny.yaml --synthetic --steps 20 --checkpoint-dir runs/smoke_local

# Real training / resume / fresh fine-tune from EMA (--resume and --init-ema are mutually exclusive)
python -m face_sr.train --config configs/face_swinir.yaml --checkpoint-dir runs/face_swinir
python -m face_sr.train --config <cfg> --resume runs/x/last.pt --checkpoint-dir runs/x
python -m face_sr.train --config configs/face_swinir_sparnethd_finetune.yaml --init-ema runs/phase_e3_30k/best.pt --checkpoint-dir runs/ft

# Final demo (needs checkpoints under runs/, not in Git)
python demo/phase_e_app.py --device cpu --headless-verify
python demo/phase_e_app.py --device cpu --port 7860
```

There is no linter configured. On this Windows machine the package is not pip-installed and `gradio` is missing: run tests with `PYTHONPATH=src`, and `tests/test_demo.py` / `tests/test_phase_e_demo.py` fail at import without gradio. `tests/test_attention.py::test_manifest_checksum_in_checkpoint` fails on Windows (CRLF from `write_text`), independent of model code. Tests use synthetic fixtures (`face_sr.data.fixtures`) and never need the real dataset; `tests/conftest.py` seeds everything with 42 per test.

## Architecture

- **Config flow**: `config.load_config(path)` deep-merges a YAML file over `DEFAULT_CONFIG`, then `validate_config` checks it. YAMLs in `configs/` are the source of truth for hyperparameters — don't hard-code them in runners/tools. `train.py` CLI flags (`--steps`, `--batch-size`, `--val-interval`, …) override config values.
- **Models**: `models/registry.build_model(config)` dispatches on `model.name` ∈ {`residual_small`, `face_attn_sr`, `face_swinir`, `face_res_unet`}. `face_attn_sr` is *not* a separate file: it is `ResidualSmall(attention=True)` (`models/residual_sr.py`). `face_res_unet` (`models/res_unet.py`, experimental, no reported results yet) is a pre-upsampling U-Net: bicubic ×4 first, then a no-BatchNorm U-Net at 256×256 down to a 32×32 bottleneck; its hyperparameters are validated in `config._validate_res_unet_config`. Adding/changing a model means updating the class, the registry, config validation, and shape/reload tests together. All models add a global bicubic skip (learn the residual over `bicubic_upsample`) and return unclamped output.
- **Degradation** (`data/degrade.py`): Track A = torchvision tensor bicubic with antialias (the clean protocol used for all test-set comparisons and standard validation); `sparnethd_style_degrade` = random blur/resize/noise/JPEG for robust fine-tuning. Track A must stay bit-compatible to compare with past results; degradation must be deterministic given seeds (tested).
- **Data/splits** (`data/manifest.py`, `tools/prepare_manifest.py`): manifests map to the official CelebA partition (train 24,183 / val 2,993 / test 2,824). Fallback 80/10/10 split is a different protocol — never mix results. Validation selects checkpoints; test is only for final numbers. Split leakage is tested.
- **Training**: `train.py` holds `train_steps` + CLI loop. Checkpoint I/O, integrity validation and latest-valid discovery live in `checkpoints.py`; dataset construction, resume, EMA init, AMP (`bf16_auto`) and worker seeding live in `training_setup.py`. `train.py` re-exports those helpers only for backward compatibility with old scripts — new code should import from `face_sr.checkpoints` / `face_sr.training_setup` directly and must not duplicate resume logic.
- **Checkpoint contract**: contains `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, step, config, seed, manifest checksum, best/last val metric, and `ema_state_dict` when EMA is enabled. `best.pt` = best val PSNR, `last.pt` = for exact resume. `--resume` restores everything; `--init-ema` loads only EMA weights and restarts optimizer/scheduler/step at 0. Old CNN checkpoints have raw weights only (EMA was added with SwinIR). Schema changes must keep old checkpoints loadable.
- **Inference** (`inference.py`): `select_checkpoint_weights` modes `auto` (EMA if present else raw), `ema` (strict), `raw`. Inputs: 64×64 LR, 128×128 LR (→512, demo only), or square ≥256 HR (Track A applied, so PSNR is computable). No face detection/alignment.
- **Metrics** (`metrics.py`): PSNR/SSIM on RGB, `data_range=1.0`, `crop_border=4`, averaged per image then over split. Never compute PSNR/SSIM on real LR photos (no paired HR). Every reported number must state split, degradation, raw vs EMA weights, and metric protocol.
- **`tools/`**: single-purpose scripts per project phase (milestone/phase E evaluations, SPARNetHD-style 256-image frozen benchmark in `data/benchmarks/val_sparnethd_256.json`, packaging). `modal_*.py` / `submit_*.py` run training/eval on Modal GPUs (A100) and import `modal`, which is not a declared dependency. Keep old APIs used by these acceptance scripts; if you must change one, update tool, test and docs together.
- **Interpretability** (`src/face_sr/interpret/`, notebooks in `interpretability/` generated by `tools/build_layer_inspection_notebooks.py` — edit the generator, not the .ipynb): forward hooks that never touch model code (`capture_activations` always removes hooks), layer lists derived from the live model (`feature_layer_specs`), SwinIR RSTB tokens reshaped via the hook's `x_size` input, window attention captured at `...blocks.j.attn.softmax` and un-rolled for shifted blocks (`query_attention_map`). `loading.load_trained_model` refuses to run without a real checkpoint; `FACE_SR_RUNS_DIR` / `FACE_SR_LAYER_OUTPUT_DIR` override paths. Figures go to git-ignored `outputs/layer_inspection/`.
- **Demo**: `demo/phase_e_app.py` is the final Gradio demo; `demo/app.py` is the old MVP kept for reference. Don't put experiment logic in the demo.

## Repo conventions

- `data/` (except tracked benchmark JSON), `runs/`, `submission/` and `*.pt/*.pth/*.ckpt` are git-ignored; never commit datasets, checkpoints or logs.
- Branch names: `feature/…`, `fix/…`, `docs/…`, `refactor/…`.
- `eda/` holds EDA notebooks (generated by `tools/build_eda_notebooks.py`). `bao_cao_hoc_sau_va_ung_dung.tex` is the LaTeX report draft; `.agent/soict-dl-report-generator/SKILL.md` describes how the report is written (5-chapter SOICT format, no invented numbers — use `[TODO: Verify from logs - …]` for anything not backed by code/logs).
- Further detail: `docs/ARCHITECTURE.md`, `docs/TRAINING_AND_EVALUATION.md`, `docs/PROJECT_STRUCTURE.md`, `docs/GETTING_STARTED.md`.
