# Face-SR: khôi phục độ phân giải ảnh khuôn mặt bằng học sâu

Đồ án IT4653 xây dựng hệ thống phóng ảnh khuôn mặt đã crop lên **4 lần** và so sánh bốn phương pháp: bicubic, CNN phần dư, CNN có spatial attention và FaceSwinIR. FaceSwinIR E3 được train từ đầu trên LR bicubic; bản fine-tune 5k tiếp tục học từ E3 với LR tổng hợp có blur, noise và JPEG. Demo Gradio hiển thị các đầu ra cạnh nhau. Hệ thống không tự phát hiện hay căn chỉnh khuôn mặt.

**Đọc trước:** [báo cáo tiếng Việt (PDF)](reports/IT4653_FaceSR_Report.pdf) giải thích bài toán, kiến trúc, PSNR/SSIM, kết quả và giới hạn; [hướng dẫn gói nộp](SUBMISSION.md) ghi cách cài và chạy trên máy khác.

## Chạy demo từ gói nộp

Giải nén gói `face_sr_demo_<commit>.zip`, mở terminal tại thư mục `face_sr/`, rồi chạy:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e '.[dev]'
python demo/phase_e_app.py --device cpu --headless-verify
python demo/phase_e_app.py --device cpu --port 7860
```

Mở `http://127.0.0.1:7860`. Đầu vào là crop mặt LR 64×64 hoặc 128×128; ảnh HR vuông từ 256×256 được đưa về 256×256 rồi tạo LR Track A để có phép đối chiếu HR và PSNR. Với LR chụp thật không có HR, demo không hiển thị PSNR. Gói source-only không có checkpoint; hãy dùng gói demo để chạy các lệnh trên. Nếu có GPU CUDA và bộ PyTorch phù hợp, có thể bỏ `--device cpu`.

## Kết quả chính và giới hạn

- Trên 2.824 ảnh **test CelebAMask-HQ với LR bicubic tổng hợp**, FaceSwinIR E3 EMA đạt 31,8298 dB PSNR và 0,8874 SSIM; ResidualSmall đạt 31,2664 dB và 0,8786 SSIM. Mô hình FaceSwinIR lớn hơn nhiều nên đây không phải đối chứng cùng compute.
- Trên 256 ảnh **validation** với cùng HR và LR tổng hợp có blur/noise/JPEG, fine-tune 5k cao hơn E3 từ 1,4921 đến 1,6651 dB, nhưng thấp hơn 0,2277 dB trên bicubic sạch.
- Ảnh LR chụp thật chưa có HR đúng cặp. Gallery chỉ phục vụ quan sát; project không tuyên bố điểm PSNR hay tỷ lệ thắng trên ảnh chụp thật.

Chi tiết giao thức, hình và checkpoint nằm trong [báo cáo PDF](reports/IT4653_FaceSR_Report.pdf) và [tóm tắt Phase E](docs/PHASE_E_FINAL_REPORT.md). [Kế hoạch MVP ban đầu](IMPLEMENTATION_PLAN.md) giải thích các mốc A–D; các phần bên dưới lưu hướng dẫn kỹ thuật và lịch sử thực nghiệm.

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

### 7. Milestone B: Spatial Attention Network & Evaluation

#### Architecture & Configuration
Milestone B introduces minimal spatial attention into each residual block of `ResidualSmall` when `attention=true` (`Conv2d(C, 1, 3, padding=1) -> Sigmoid -> multiplication with residual features`). When `attention=false`, it strictly retains the baseline architecture with 0 overhead and bit-exact backward compatibility.

- Baseline configuration: `configs/residual_small.yaml` (`name: residual_small`, `attention: false`)
- Attention configuration: `configs/face_attn_sr.yaml` (`name: face_attn_sr`, `attention: true`)

#### Parameter Comparison
| Model | Num Blocks | Channels | Trainable Parameters | Parameter Delta | Relative Overhead |
|---|---|---|---|---|---|
| **Baseline (`residual_small`)** | 6 | 48 | 439,109 | 0 (ref) | 0.00% |
| **Attention (`face_attn_sr`)** | 6 | 48 | 441,707 | +2,598 | +0.59% |

*Note: The parameter delta (+2,598 parameters) comes strictly from 6 blocks × (48 × 1 × 3 × 3 + 1) = 6 × 433 = 2,598 weights and biases.*

#### Training on Pilot Real Data (500 steps)
```bash
# Train Baseline (no attention):
python -m face_sr.train --config data/pilot_baseline_real.yaml --checkpoint-dir runs/milestone_b_baseline

# Train Attention (spatial attention enabled):
python -m face_sr.train --config data/pilot_attention_real.yaml --checkpoint-dir runs/milestone_b_attention
```

#### Evaluation & 5-Panel Comparison Grid
Evaluate both models against Bicubic on the 64 validation IDs and export the 5-panel comparison (`LR (NN) | Bicubic | Baseline CNN | Attention CNN | HR`):
```bash
python tools/evaluate_milestone_b.py
```

#### Pilot Results on 64 Validation IDs (500 steps, batch 4, seed 42)
> [!WARNING]
> **Pilot Warning:** Kết quả dưới đây được đo trên **pilot run 500 bước** (tương đương ~4 epochs trên 512 ảnh train pilot) nhằm kiểm tra luồng tính toán, gradient flow, và độ ổn định hội tụ của spatial attention. Đây **KHÔNG** phải kết quả full run 30.000 bước của Mốc D.

| Method | Steps | Train Time (GPU RTX 4060) | Val PSNR (64 IDs) | Gain vs Bicubic | Checkpoint |
|---|---|---|---|---|---|
| **Bicubic Baseline** | N/A | N/A | 28.2518 dB | 0.0000 dB | N/A |
| **Baseline CNN (`residual_small`)** | 500 | 28.79 s | 29.3877 dB | +1.1359 dB | `runs/milestone_b_baseline/best.pt` |
| **Attention CNN (`face_attn_sr`)** | 500 | 27.82 s | 29.3656 dB | +1.1138 dB | `runs/milestone_b_attention/best.pt` |

- **Manifest Checksum:** `6ea12c9abf0fed7a2388ad3d9df2149f04e81ae5f2ab704563bcb134214b2bb0` (embedded in both checkpoints).
- **Visual Comparison:** Saved at `runs/milestone_b_comparison.png` (1280×256 px).
- **Test Set Integrity:** Test split was strictly NOT accessed during any training or validation step.

### 8. Milestone C: Interactive Demo & Comparative Inference

#### A. Unified Comparative Inference CLI
Run comparative inference using both trained checkpoints on any face image (HR or LR):
```bash
# 5-Panel comparison: LR (NN) | Bicubic | Baseline CNN | Attention CNN | Ground Truth HR
python -m face_sr.inference \
  --checkpoint runs/milestone_b_baseline/best.pt \
  --attention-checkpoint runs/milestone_b_attention/best.pt \
  --input data/CelebAMask-HQ/CelebA-HQ-img/1000.jpg \
  --output runs/inference/comparison_5p.png
```

#### B. Interactive Web Demo (Gradio)
Launch the interactive web UI to test aligned face super-resolution interactively:
```bash
# Start Gradio demo on local port 7860:
python demo/app.py \
  --baseline-checkpoint runs/milestone_b_baseline/best.pt \
  --attention-checkpoint runs/milestone_b_attention/best.pt \
  --port 7860

# Verify demo pipeline headlessly (without web server, for CI/automated testing):
python demo/app.py --headless-verify
```

#### C. Fallback Static Comparison Grid
If UI presentation is unavailable on the machine, generate static side-by-side grids directly from checkpoints:
```bash
python tools/evaluate_milestone_b.py
```

> [!WARNING]
> **Lưu ý quan trọng về tính chân thực (Hallucination Disclaimer):**
> Mô hình Super-Resolution có thể tạo ra các chi tiết nhân tạo không có thật trên khuôn mặt gốc, đặc biệt với ảnh có độ mờ lớn, góc chụp nghiêng, điều kiện ánh sáng phức tạp hoặc ảnh ngoài phân phối huấn luyện (out-of-distribution). Kết quả chỉ mang tính minh họa kỹ thuật, không dùng cho mục đích định danh pháp lý.

### 9. Milestone D: Final Full-Scale Benchmark & Test-Set Evaluation

#### Training Setup (Trained from Scratch)
Both Baseline (`ResidualSmall`) and Attention (`FaceAttnSR`) models were trained completely from scratch on the full official CelebAMask-HQ split (24,183 train images, 2,993 val images) for **30,000 steps** on NVIDIA GeForce RTX 4060 Laptop GPU with native Bfloat16 AMP:
- **Baseline Configuration:** [`configs/final_baseline.yaml`](configs/final_baseline.yaml) (`attention: false`, seed: 42, batch: 16, lr: 0.0002)
- **Attention Configuration:** [`configs/final_attention.yaml`](configs/final_attention.yaml) (`attention: true`, seed: 42, batch: 16, lr: 0.0002)
- **Manifest SHA-256:** `f970543de6a055815e41166c13e188d130d694433a02d3d69d2e232b7b9dfe40` (embedded into all saved checkpoints).

```bash
# Train Baseline (30,000 steps):
python -m face_sr.train --config configs/final_baseline.yaml --checkpoint-dir runs/final_baseline

# Train Attention (30,000 steps):
python -m face_sr.train --config configs/final_attention.yaml --checkpoint-dir runs/final_attention
```

#### Single-Pass Test Set Evaluation
The official test split (**2,824 images**) was evaluated in a single pass using the validation-selected `best.pt` checkpoints. Both PSNR and SSIM were computed per-image and averaged:
```bash
python tools/evaluate_milestone_d.py \
  --baseline-checkpoint runs/final_baseline/best.pt \
  --attention-checkpoint runs/final_attention/best.pt \
  --manifest data/splits/manifest.csv \
  --images-root data/CelebAMask-HQ/CelebA-HQ-img \
  --output-dir runs/milestone_d
```

#### Official Test Set Benchmark Results (2,824 CelebAMask-HQ Test Images)

| Phương pháp | Tham số | Train Steps | Thời gian train thực* | Test Mean PSNR | Test Mean SSIM | Tăng so với Bicubic |
|---|---|---|---|---|---|---|
| **Bicubic (Interpolation)** | 0 | N/A | N/A | 28.4880 dB | 0.8241 | — |
| **Residual Baseline CNN** | 439,109 | 30,000 | 3,890.26 s (~64.8 m) | **31.2664 dB** | **0.8786** | **+2.7785 dB** / +0.0544 |
| **Spatial Attention CNN** | 441,707 | 30,000 | 5,477.79 s (~91.3 m) | **31.2564 dB** | **0.8785** | **+2.7684 dB** / +0.0543 |

*\*Lưu ý về thời gian train: Thời gian wall-clock của Attention (5,477.79 s) ghi nhận một khoảng bất thường ở chặng 15k→20k mất ~2,329 s do hệ thống chuyển sang trạng thái sleep/suspend, trong khi các chặng 5k bước khác chỉ mất ~600–666 s. Do đó con số wall-clock này không phản ánh chênh lệch tính toán (computational overhead) thực tế giữa hai kiến trúc và không dùng để kết luận về tốc độ.*

- **Chênh lệch Attention vs Baseline (seed 42):**
  - $\Delta \text{PSNR} = -0.01004\text{ dB}$ (Baseline cao hơn $0.01004\text{ dB}$ ở run seed 42 này)
  - $\Delta \text{SSIM} = -0.00008$
- **Phân bố chi tiết theo từng ảnh (2,824 ảnh test):**
  - **42.6% số ảnh:** Attention đạt PSNR cao hơn Baseline (ví dụ ID 9980: $+0.21\text{ dB}$, ID 22418: $+0.20\text{ dB}$, ID 14040: $+0.20\text{ dB}$).
  - **57.4% số ảnh:** Baseline đạt PSNR cao hơn Attention (ví dụ ID 23352: $-0.35\text{ dB}$, ID 3517: $-0.32\text{ dB}$).

#### Phân tích & Kết luận Khoa học (Honest Reporting)
1. **Hiệu quả tái tạo khuôn mặt:** Cả hai mô hình CNN học sâu đều vượt trội áp đảo nội suy Bicubic với mức tăng rất lớn **$+2.77\text{ dB}$ PSNR** và **$+0.054$ SSIM**, tái tạo sắc nét cấu trúc mắt, lông mày và khuôn miệng từ ảnh LR $64 \times 64$.
2. **Vai trò của Spatial Attention:** Với cùng kiến trúc backbone (`ResidualSmall`, 6 blocks, 48 channels) và hàm mất mát L1 chuẩn, cơ chế spatial attention một kênh dạng tối thiểu chỉ làm thay đổi nhẹ phân bố trọng số tái tạo: tập trung sắc nét hơn vào các chi tiết cục bộ đặc trưng ở một số khuôn mặt, nhưng gây dao động nhẹ ở các vùng da phẳng. Hai mô hình gần như hòa về độ lớn; baseline cao hơn 0.01004 dB trong run seed 42 này. Với chỉ một training seed, chưa thể kết luận attention luôn kém hoặc hai phương pháp tương đương trên các lần train khác.
3. **Artifacts bàn giao:**
   - Dữ liệu chi tiết từng ảnh: [`runs/milestone_d/test_metrics.csv`](runs/milestone_d/test_metrics.csv)
   - Thống kê tóm tắt: [`runs/milestone_d/summary.json`](runs/milestone_d/summary.json)
   - Lưới ảnh so sánh đối chứng 6 hàng: [`runs/milestone_d/visual_comparison_grid.png`](runs/milestone_d/visual_comparison_grid.png)
   - Thư mục ảnh đối chứng đơn lẻ: [`runs/milestone_d/comparisons/`](runs/milestone_d/comparisons/)
4. **Hạn chế nghiên cứu:** Toàn bộ kết quả đối chứng hiện chỉ được thực hiện trên một training seed duy nhất (seed 42). Cần huấn luyện lặp lại với nhiều random seeds khác nhau trong các nghiên cứu tiếp theo để có kết luận khái quát toàn diện.

## FaceSwinIR EMA demo: E3 and fine-tune 5k

The separate Gradio entrypoint `demo/phase_e_app.py` compares LR, Bicubic, ResidualSmall, E3 EMA, and fine-tune 5k EMA. The original Milestone C demo stays available. For a native LR face crop, use `64×64` or `128×128`: the models return `256×256` or `512×512`, respectively. The UI presents fine-tune 5k as the main result for real LR, with E3 for comparison. An HR `256×256` image, or a larger square HR image resized to `256×256`, is degraded with Track A before either model sees it. The demo does not detect or align faces. HR and PSNR appear only when an HR input is supplied; PSNR is RGB with `crop_border=4`.

Required local checkpoints:

- `runs/final_baseline/best.pt`
- `runs/phase_e3_30k/best.pt` (step 30,000, EMA, SHA-256 `40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323`)
- `runs/phase_e4_finetune_5k/checkpoint_step_5000.pt` (step 5,000, EMA, SHA-256 `7b8ef3632ffc71337b7bd7c5763b41d32c970703af7968d039fb0bc1ab3a08da`)

From the repository root in the installed environment:

```bash
# Verify the real checkpoints on CPU without opening a browser.
python demo/phase_e_app.py --device cpu --headless-verify

# Launch the demo locally; visit http://127.0.0.1:7860.
python demo/phase_e_app.py --device cpu --port 7860
```

If CUDA is available, omit `--device cpu` to use the GPU. When local data is present, the UI lists native LR examples and six deterministic validation examples. Five additional native `128×128` crops can be reproduced from already downloaded WIDER FACE source images (metadata and attribution in `tools/real_lr_native128_extra_manifest.json`):

```bash
python tools/prepare_real_lr_e4c.py --manifest tools/real_lr_native128_extra_manifest.json --out-dir runs/real_lr_e4c/native128_extra --source-dir runs/real_lr_e4c/sources --offline
```

For a static comparison, open `runs/real_lr_e4c/native128_extra/comparison_grid.png` or the earlier `runs/real_lr_e4c/native128_practical/e3_vs_5k/comparison_page_1.png`. The extra crops were selected from LR inputs before inference and have no HR reference; their WIDER FACE source license is recorded in the manifest. Keep source and derived images, checkpoints, and dataset files outside Git. Fine-tune 5k can clean compression and noise, but heavily blurred faces may remain blurry and SR can invent facial details.

To reproduce the labeled final gallery of 25 native LR crops from 20 source scenes (10 at 64×64 and 15 at 128×128), run:

```bash
python tools/build_final_real_lr_gallery.py --device cpu
```

The pages and input/checkpoint provenance are written to `runs/final_real_lr_gallery/`. This local-only gallery uses the frozen source manifests, verifies each crop's RGB checksum, and does not invent HR or PSNR. On a CUDA machine, use `--device cuda`. The 64×64 pages are a difficult stress set; the 128×128 pages are the more useful demo examples. See [the final report](docs/PHASE_E_FINAL_REPORT.md) for the evidence and its limits.

## Phase E4b: Frozen final test comparison

The FaceSwinIR EMA checkpoint was selected on validation and frozen before this test run (step 30,000; SHA-256 `40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323`). Commit `b8a57cd` fixed the evaluator before the Modal run. The evaluation used the `test` split (2,824 unique image IDs), Track A bicubic antialias degradation, RGB PSNR/SSIM with `crop_border=4`, and one pass over all images. Six visual IDs were selected by a model-independent SHA-256 rank before inference. The run used an NVIDIA A10 on Modal and took 246.39 seconds total, with 1.469 GiB peak GPU memory reserved.

| Method | Parameters | Test PSNR (dB) | Test SSIM |
|---|---:|---:|---:|
| Bicubic | 0 | 28.4880 | 0.8241 |
| ResidualSmall | 439,109 | 31.2664 | 0.8786 |
| FaceAttnSR | 441,707 | 31.2564 | 0.8785 |
| **FaceSwinIR EMA** | **11,900,199** | **31.8298** | **0.8874** |

FaceSwinIR EMA exceeds ResidualSmall by **0.5633 dB** PSNR (paired bootstrap 95% CI `[0.5528, 0.5737]`, 2,812/2,824 images higher) and FaceAttnSR by **0.5733 dB** (`[0.5629, 0.5839]`). These are test-set results for one training seed and the synthetic Track A degradation. FaceSwinIR has substantially more parameters and compute than either CNN, so this comparison does not isolate the effect of attention or establish a compute-matched architectural improvement.

Local artifacts (downloaded from Modal, ignored by Git): [summary](runs/phase_e4b_test/summary.json), [per-image CSV](runs/phase_e4b_test/test_metrics.csv), [comparison grid](runs/phase_e4b_test/visual_comparison_grid.png), and [runtime](runs/phase_e4b_test/runtime.json). The guarded runner is `tools/modal_phase_e4b_test.py`; it refuses to evaluate again while the final summary exists on the volume.

## Phase E4c: exploratory real-LR evaluation

`tools/real_lr_e4c_manifest.json` freezes 30 native-pixel `64×64` face crops from 20 distinct scene images in the WIDER FACE **calibration subset** hosted by [OVT-NPU](https://huggingface.co/datasets/OVT-NPU/Widerface_small). Faces span approximately 15–63 pixels in the source scene. The crop is copied directly from the downloaded JPEG: this project does not resize or synthetically degrade it. These images are outside CelebAMask-HQ. There is no paired HR reference, so **PSNR/SSIM are not computed**. The mirror's CC BY-NC-ND 4.0 terms limit this to local, noncommercial evaluation; do not publish modified image assets from this set.

```bash
# Download the 20 source JPEGs, verify SHA-256, and recreate 30 crops outside Git.
PYTHONPATH=src:. python tools/prepare_real_lr_e4c.py

# Run Bicubic, ResidualSmall, and the frozen FaceSwinIR EMA checkpoint on CPU.
PYTHONPATH=src:. python tools/evaluate_real_lr_e4c.py project

# Optional: in an isolated Python 3.10 environment with BasicSR 1.4.2,
# GFPGAN 1.3.8, facexlib 0.3.0, torch 2.0.1, and torchvision 0.15.2,
# download the official reference weights, then run:
mkdir -p runs/real_lr_e4c/models
curl -L https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -o runs/real_lr_e4c/models/RealESRGAN_x4plus.pth
curl -L https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth -o runs/real_lr_e4c/models/GFPGANv1.3.pth
PYTHONPATH=src:.:runs/real_lr_e4c/vendor python tools/evaluate_real_lr_e4c.py references

```

The earlier A–E review sheets remain as historical local artifacts, but no blinded scoring is planned or reported. Use the labeled comparison pages in `runs/final_real_lr_gallery/` for the project demo. GFPGAN receives the same `64×64` crop resized to its required `512×512` input, but the crop is **not landmark aligned**; its result is an exploratory stress test rather than a fair measure of fully configured GFPGAN. All image assets, third-party weights, and checkpoints remain ignored by Git. The current real-LR test measures visual usability, not quantitative restoration accuracy or identity preservation.

Local CPU run: all 30 samples yielded `256×256` outputs for all five methods. Mean time per crop was 0.723 s for both project models together, 0.458 s for Real-ESRGAN, and 1.708 s for the GFPGAN probe (four CPU threads). In manual inspection, FaceSwinIR E3 often remained close to Bicubic on these real crops; Real-ESRGAN produced much sharper but sometimes invented details, while the unaligned GFPGAN probe could markedly alter facial features. These are exploratory observations, not human preference scores. See the [native-LR contact sheet](runs/real_lr_e4c/native_lr_contact_sheet.png) and [six named comparisons](runs/real_lr_e4c/named_overview_6.png).

The 64×64 set is a **stress test** with many severely blurred or occluded faces, not a representative application sample. A follow-up used ten native `128×128` crops chosen from more legible input scenes before inference; the fully convolutional models returned `512×512` outputs. FaceSwinIR E3 looked close to Bicubic in this exploratory run, while Real-ESRGAN looked sharper with unverified fine details. The Gradio demo now accepts these larger LR crops and compares E3 with the fine-tune 5k model. See the [128×128 follow-up report](runs/real_lr_e4c/native128_practical/REPORT.md) and [E3 versus 5k comparison pages](runs/real_lr_e4c/native128_practical/e3_vs_5k/comparison_page_1.png). No HR reference or PSNR exists for this follow-up either.

## Experimental SPARNetHD-style fine-tuning

SPARNetHD trains on high-quality faces and synthesizes varied LR inputs with blur, scale changes, noise, and JPEG compression. The optional `sparnet_hd` mode here adapts that *data synthesis strategy* to the fixed `64×64` LR input of FaceSwinIR. It is not an exact reproduction of SPARNetHD. The default Track A data path and the frozen E3 checkpoint remain unchanged.

`configs/face_swinir_sparnethd_finetune.yaml` configures this mode for the **training** split only:
- `data.train_degradation: sparnet_hd`
- `data.track_a_probability: 0.2` (on average 20% clean Track A samples, 80% randomly degraded samples)
- `data.sparnet_hd`: configurable ranges for Gaussian blur, box blur, median filter, motion blur, intermediate downsampling sizes (`[32, 64]`), sensor noise (`[0.0, 6.0]` on 0–255 scale), and JPEG quality (`[50, 95]`).
- **Validation remains strictly on standard Track A clean bicubic downsampling.**

> [!IMPORTANT]
> **Synthetic LR Disclaimer:** The generated LR inputs are strictly synthetic augmentations based on SPARNetHD heuristics, **not** genuine camera paired captures. This pilot recipe is exploratory and does **not** constitute demonstrated proof of improvement on real-world photo captures. Real-world evaluation must rely on visual inspection of facial geometry on native LR crops, not clean synthetic validation PSNR alone.

### Running Fine-Tuning vs Resuming

1. **Start a new pilot from frozen E3 EMA weights** (step 0, fresh Adam optimizer and cosine scheduler, recording source checkpoint SHA-256 provenance):
```bash
python -m face_sr.train \
  --config configs/face_swinir_sparnethd_finetune.yaml \
  --init-ema runs/phase_e3_30k/best.pt \
  --checkpoint-dir runs/sparnethd_style_finetune
```

2. **Resume an interrupted fine-tuning run** (restores optimizer, scheduler, step count, and preserves source EMA provenance):
```bash
python -m face_sr.train \
  --config configs/face_swinir_sparnethd_finetune.yaml \
  --resume runs/sparnethd_style_finetune/last.pt \
  --checkpoint-dir runs/sparnethd_style_finetune
```
`--init-ema` and `--resume` are mutually exclusive. Attempting to resume a Track A checkpoint into SPARNetHD mode without `--init-ema` will fail with an error.

This is a 5,000-step **pilot recipe**, not a demonstrated improvement. Before a longer training run, compare the frozen E3 model and fine-tuned model on the same clean validation images, a fixed-seed degradation holdout, and native LR face crops. Do not use the test split for tuning.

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

