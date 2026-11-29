# Phase E: final Face-SR handoff

## What the project demonstrates

The project has a reproducible ×4 Face-SR pipeline, a frozen E3 FaceSwinIR checkpoint trained on clean Track A bicubic faces, and a fine-tune 5k checkpoint trained with SPARNetHD-style synthetic blur, noise, resizing, and JPEG. The Gradio demo labels Bicubic, ResidualSmall, E3 EMA, and fine-tune 5k EMA. For native LR crops, 5k is the practical default and E3 remains visible for comparison; for clean synthetic LR, E3 is the stronger checkpoint.

The main research result is a measured **tradeoff** between clean bicubic reconstruction and robustness to the *synthetic* degradations used here. The project does **not** establish a numeric improvement on real photographed LR faces, since those crops have no aligned HR reference.

## Frozen checkpoints and evaluation

| Checkpoint | Source and use | SHA-256 |
|---|---|---|
| E3 `runs/phase_e3_30k/best.pt` | FaceSwinIR EMA, step 30,000, clean Track A reference | `40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323` |
| 5k `runs/phase_e4_finetune_5k/checkpoint_step_5000.pt` | FaceSwinIR EMA, step 5,000, real-LR demo default | `7b8ef3632ffc71337b7bd7c5763b41d32c970703af7968d039fb0bc1ab3a08da` |

Both are loaded from `ema_state_dict` with strict state-dict matching. The demo refuses a missing or wrong checkpoint. The [checkpoint archive](CHECKPOINTS.md) uses Git LFS. Dataset images and generated galleries stay outside Git.

The final CelebAMask-HQ **test** result belongs to E3 only: 31.8298 dB PSNR and 0.8874 SSIM on 2,824 Track A bicubic examples, versus 31.2664 dB and 0.8786 for ResidualSmall. This single-seed comparison is not compute matched. The 5k checkpoint was not evaluated on that final test set. See `runs/phase_e4b_test/summary.json` for the frozen test record.

For 5k versus E3, the paired evaluation uses **256 fixed validation faces** with the same HR targets, RGB PSNR/SSIM, `crop_border=4`, and four LR generation presets. Results below are means from `runs/phase_e4_finetune_5k/benchmark_eval/step_5000/sparnethd_256_val_paired_summary.json`:

| Synthetic LR preset | E3 PSNR | 5k PSNR | 5k − E3 |
|---|---:|---:|---:|
| Track A bicubic | 31.7361 | 31.5085 | −0.2277 dB |
| SPARNetHD mild | 26.4245 | 27.9509 | +1.5264 dB |
| SPARNetHD medium | 24.7882 | 26.4533 | +1.6651 dB |
| SPARNetHD severe | 23.2581 | 24.7502 | +1.4921 dB |

These presets simulate degradations; their scores cannot be read as scores on camera-captured LR–HR pairs. On the full 2,993-image clean Track A validation set, E3 measured 31.7442 dB and 5k measured 31.5216 dB (−0.2226 dB). The 5k value is recorded in `runs/phase_e4_finetune_5k/finetune_5k_report.json`.

## Real LR gallery and interpretation

The labeled local gallery has **25 native LR face crops from 20 source scenes**: ten 64×64 crops from the pre-existing medium face-size tier, ten earlier 128×128 practical crops, and five additional 128×128 crops. Source URLs, scene checksums, crop coordinates, and RGB pixel checksums are in `tools/real_lr_e4c_manifest.json`, `runs/real_lr_e4c/native128_practical/manifest.json`, and `tools/real_lr_native128_extra_manifest.json`. All crops were selected from LR pixels or face-size metadata without ranking model outputs. The final 25-image subset was assembled after earlier exploratory comparisons; it is a demo gallery, not a blinded or statistically representative test set.

Generate the named LR / Bicubic / ResidualSmall / E3 / 5k pages and machine-readable provenance locally:

```bash
python tools/build_final_real_lr_gallery.py --device cpu
```

Open `runs/final_real_lr_gallery/native128_page_1.png` through `native128_page_3.png` for the more legible cases, then `native64_page_1.png` and `native64_page_2.png` for difficult cases. The gallery validates the native RGB crop checksum before inference. The optional reference Real-ESRGAN outputs for the ten earlier 128×128 crops are in `runs/real_lr_e4c/native128_practical/comparisons/`; they do not supply ground truth and are not included in the 25-image paired gallery.

Manual inspection of the existing labeled 128×128 comparisons found that 5k often gives cleaner facial regions than E3 on moderately degraded inputs. Some heavily blurred or obscured inputs remain similar across methods, and smoothing may erase texture. This is an exploratory visual observation, not a measured win rate or proof that missing facial details were recovered. There is **no real paired HR** for these images, so the gallery has no PSNR/SSIM or identity-fidelity claim. The WIDER FACE mirror assets are for internal noncommercial evaluation under their recorded terms; do not publish the modified gallery images.

## Demo and handoff

From the repository root, with dependencies installed and the three local checkpoints present:

```bash
python demo/phase_e_app.py --device cpu --headless-verify
python demo/phase_e_app.py --device cpu --port 7860
```

Open `http://127.0.0.1:7860`. The demo accepts pre-cropped LR 64×64 or 128×128 faces; it returns ×4 outputs. For an HR 256×256 face, it first creates a Track A synthetic LR and then reports RGB PSNR against that HR. It does not detect or align faces. Native LR input has no HR panel or PSNR. The historical Milestone C demo is still at `demo/app.py`.

At handoff, the gallery generator passed all 25 RGB checksum checks and saved five labeled pages plus `summary.json`. The real checkpoints passed CPU headless verification on HR, LR64, LR128, one native LR crop, and one validation image. The observed CPU inference times in that run were about 1.2–1.4 s for LR64/HR and 4.3–4.8 s for LR128. Gradio returned HTTP 200; its `/process_image` endpoint returned all six 256×256 panels and RGB PSNR for a validation HR image. The legacy demo's headless check passed. `python -m pytest -q` passed 106 tests, and `git diff --check` was clean. No browser screenshot was captured in this handoff.

Use the 5k model when demonstrating a recognisable native LR face and show E3 beside it. Include one clean Track A HR example to make the fidelity tradeoff visible. Include one very blurry real face to show the limit: detail absent from the LR image cannot be verified by this demo. A future real paired ×4 face dataset or controlled capture would be needed before claiming quantitative generalization to photographed faces. Additional fine-tuning should follow a specific recurring failure seen on held-out real faces, not the synthetic validation score alone.
