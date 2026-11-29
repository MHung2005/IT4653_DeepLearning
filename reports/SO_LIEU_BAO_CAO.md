# Tổng hợp số liệu cho báo cáo (cập nhật 29/11/2026)

Mọi con số dưới đây đều có nguồn (file log, checkpoint, CSV hoặc tài liệu trong repo); chỗ nào chưa có nguồn thì ghi `[TODO: Verify from logs - …]`. Khi đưa vào báo cáo, luôn ghi kèm **split**, **degradation**, **trọng số raw hay EMA** và **giao thức đo**.

**Giao thức chung (trừ khi ghi khác):**
- **Dữ liệu:** CelebAMask-HQ, chia theo partition CelebA chính thức: train 24.183 / val 2.993 / test 2.824. Manifest SHA-256 `f970543de6a055815e41166c13e188d130d694433a02d3d69d2e232b7b9dfe40`.
- **Suy giảm Track A:** HR 256×256 → LR 64×64 bằng bicubic có antialias (torchvision).
- **Chỉ số:** PSNR/SSIM trên RGB, `data_range=1.0`, `crop_border=4`; lấy trung bình theo từng ảnh rồi trung bình trên toàn split.
- **Seed:** 42 cho mọi run (một seed duy nhất).

---

## 1. Dữ liệu (EDA, `eda/01`–`05`, chạy lại 28/11/2026)

| Nội dung | Số liệu | Nguồn |
|---|---|---|
| Tổng số ảnh | 30.000 ảnh, 30.000 ID duy nhất | `eda/01` |
| Train / Val / Test | 24.183 (80,61 %) / 2.993 (9,98 %) / 2.824 (9,41 %) | `eda/01` |
| Rò rỉ dữ liệu | 0 ID giao nhau giữa mọi cặp split | `eda/01` |
| Trung bình kênh màu (200 ảnh train) | R 0,5227 ± 0,2975; G 0,4248 ± 0,2727; B 0,3726 ± 0,2686; toàn bộ trong [0, 1] | `eda/02` |
| Độ nét (phương sai Laplacian, 100 ảnh) | mean 132,48; median 114,19; min 19,65; max 721,57 | `eda/04` |
| Mật độ năng lượng cạnh bị mất theo vùng | mắt 0,270; miệng 0,172; má 0,359 | `eda/04` |
| Ảnh mặt thực (WIDER FACE) | 30 crop: tiny 8, small 11, medium 11; mặt tầng "tiny" rộng khoảng 17–22 px | `eda/05`, `tools/real_lr_e4c_manifest.json` |
| PSNR giữa ảnh phóng to và một HR không ghép cặp | 7,75 dB, minh họa vì sao **không** tính PSNR/SSIM trên ảnh LR thực | `eda/05` |

`eda/03` minh họa bằng phổ Fourier: với bán kính r > 32 (vượt tần số Nyquist của LR 64×64), năng lượng phổ của ảnh bicubic giảm mạnh so với HR.

---

## 2. Cấu hình huấn luyện các mô hình

| | ResidualSmall | FaceAttnSR | FaceSwinIR (E3) | FaceResUNet |
|---|---|---|---|---|
| Tham số train được | 439.109 | 441.707 | 11.900.199 | 3.384.707 |
| Khối lượng tính toán / ảnh 64×64 (GMAC)¹ | 2,89 | 2,90 | 53,56 | 19,39 |
| Thời gian CPU / ảnh¹ | 27 ms | 27 ms | 817 ms | 153 ms |
| Số bước | 30.000 | 30.000 | 30.000 | 30.000 |
| Batch | 16 | 16 | 32 | 16 |
| Optimizer | Adam, lr 2e-4 | Adam, lr 2e-4 | Adam (0,9; 0,99), lr 2e-4 | Adam (0,9; 0,99), lr 2e-4 |
| Scheduler | không (lr cố định) | không (lr cố định) | warmup 2k + cosine, `total_steps=200k`² | warmup 1k + cosine, `total_steps=30k` |
| EMA | không | không | 0,999 | 0,999 |
| AMP | bf16_auto | bf16_auto | bf16_auto | bf16_auto |
| Checkpoint đánh giá | `best.pt`, raw, step 30k | `best.pt`, raw, step 30k | `best.pt`, EMA, step 30k | `best.pt`, EMA, step 28k |
| Thời gian train | 3.890 s (khoảng 64,8 phút) | 5.478 s³ | [TODO: Verify from logs - thời gian và GPU của E3] | 6.223 s (khoảng 1 giờ 44 phút) trên GPU L4 (Colab), khoảng 4,8–6,0 step/s, đỉnh VRAM 1,83 GB |

¹ Đo trên máy cá nhân ngày 29/11/2026 bằng `torch.utils.flop_counter` (tính số phép nhân-cộng), CPU 4 luồng, batch 1, đầu vào 64×64, trung bình 10 lần chạy. Chỉ dùng để so sánh tương đối giữa các model.
² E3 dừng ở 30k bước trên một lịch cosine thiết kế cho 200k bước, nên lr lúc dừng vẫn khoảng 1,9e-4, tức chưa annealing. Đây là điểm cần nêu khi so sánh.
³ Run Attention có một đoạn máy bị sleep ở chặng 15k→20k (khoảng 2.329 s), nên thời gian wall-clock không phản ánh chi phí tính toán thực (`docs/DEVELOPMENT_HISTORY.md`).

**Cấu hình FaceResUNet** (`configs/face_res_unet.yaml`):
- Phóng bicubic ×4 trước, sau đó U-Net xử lý ở 256×256.
- `base_channels=32`, `channel_mults=[1,2,4,4]`: 256 → 128 → 64 → bottleneck 32×32.
- 2 ResidualBlock mỗi mức, 2 block ở bottleneck.
- Không dùng norm, skip dạng concat, upsample bằng PixelShuffle.
- `zero_init_tail`: tại bước 0, đầu ra đúng bằng ảnh bicubic.
- Cộng skip bicubic toàn cục; loss L1.

---

## 3. Kết quả chính trên tập test (2.824 ảnh, Track A)

| Phương pháp | Tham số | PSNR (dB) | SSIM | Δ PSNR so với Bicubic |
|---|---:|---:|---:|---:|
| Bicubic | 0 | 28,4880 | 0,8241 | — |
| ResidualSmall (raw) | 439.109 | 31,2664 | 0,8786 | +2,7784 |
| FaceAttnSR (raw) | 441.707 | 31,2564 | 0,8785 | +2,7684 |
| **FaceResUNet (EMA)** | 3.384.707 | **31,5702** | **0,8833** | **+3,0823** |
| **FaceSwinIR E3 (EMA)** | 11.900.199 | **31,8298** | **0,8874** | +3,3418 |

Nguồn: hàng Bicubic, ResidualSmall, FaceAttnSR và FaceSwinIR lấy từ E4b (`docs/DEVELOPMENT_HISTORY.md`, `runs/phase_e4b_test/`). Hàng FaceResUNet lấy từ `runs/face_res_unet/eval/summary.json`. Khi chạy lại Bicubic, ResidualSmall và FaceAttnSR ở lần đánh giá FaceResUNet, kết quả **trùng khớp đến 4 chữ số thập phân** với E4b, nên giao thức đo của hai lần là như nhau.

### So sánh từng cặp trên cùng ảnh (test, bootstrap 10.000 lần, seed 42, CI 95 %)

| So sánh | Δ PSNR (dB) | CI 95 % | Δ SSIM | Số ảnh cao hơn |
|---|---:|---|---:|---:|
| FaceResUNet − Bicubic | +3,0823 | [3,0452; 3,1199] | +0,0592 | 2.824 / 2.824 |
| FaceResUNet − ResidualSmall | +0,3038 | [0,2979; 0,3097] | +0,0047 | 2.807 / 2.824 (99,4 %) |
| FaceResUNet − FaceAttnSR | +0,3138 | [0,3078; 0,3199] | +0,0048 | 2.810 / 2.824 (99,5 %) |
| FaceSwinIR − ResidualSmall | +0,5633 | [0,5528; 0,5737] | — | 2.812 / 2.824 |
| FaceSwinIR − FaceAttnSR | +0,5733 | [0,5629; 0,5839] | — | — |
| FaceAttnSR − ResidualSmall | −0,0100 | — | −0,0001 | 42,6 % số ảnh |

- FaceSwinIR so với FaceResUNet: chênh khoảng **+0,26 dB** (31,8298 − 31,5702). Đây chỉ là hiệu hai giá trị trung bình, **không có CI ghép cặp** vì máy cục bộ không có CSV theo từng ảnh của E4b. [TODO: Verify from logs - CI ghép cặp SwinIR và FaceResUNet nếu có `runs/phase_e4b_test/test_metrics.csv`]
- **Phân bố theo từng ảnh (FaceResUNet − ResidualSmall, test):** trung vị +0,277 dB, nhỏ nhất −0,315 dB (ảnh 6070), lớn nhất +1,504 dB (ảnh 18957).
- **Chia ảnh theo độ khó** (theo 4 phần tư của PSNR Bicubic): mức tăng tăng nhẹ từ ảnh khó sang ảnh dễ, hệ số tương quan 0,13.

| Nhóm theo PSNR Bicubic | Bicubic | ResidualSmall | FaceResUNet | Δ |
|---|---:|---:|---:|---:|
| Q1 (khó nhất) | 25,890 | 28,387 | 28,660 | +0,273 |
| Q2 | 27,891 | 30,686 | 30,987 | +0,301 |
| Q3 | 29,102 | 32,005 | 32,319 | +0,314 |
| Q4 (dễ nhất) | 31,070 | 33,988 | 34,315 | +0,328 |

---

## 4. Kết quả trên tập validation (2.993 ảnh, Track A, dùng để chọn checkpoint)

| Phương pháp | PSNR (dB) | SSIM | Ghi chú |
|---|---:|---:|---|
| Bicubic | 28,4233 | 0,8226 | |
| ResidualSmall (raw) | 31,1803 | 0,8775 | |
| FaceAttnSR (raw) | 31,1730 | 0,8775 | |
| FaceResUNet (EMA, step 28k) | 31,4854 | 0,8824 | khớp log lúc train (31,4854) |
| FaceSwinIR E3 (EMA, step 30k) | 31,7442 | [TODO: Verify from logs - SSIM val E3] | `docs/PHASE_E_FINAL_REPORT.md` |
| FaceSwinIR fine-tune 5k (EMA) | 31,5216 | — | train trên LR có suy giảm tổng hợp |

Với FaceResUNet trên val: hơn ResidualSmall +0,3051 dB, CI 95 % [0,2990; 0,3113], cao hơn trên 2.980 / 2.993 ảnh; hơn FaceAttnSR +0,3124 dB.

---

## 5. Quá trình huấn luyện FaceResUNet

Hình đường cong học: `runs/face_res_unet/eval/training_curves.png`. Nguồn số liệu: `train_metrics.jsonl`, validation mỗi 1.000 bước trên 2.993 ảnh.

| Step | Val PSNR raw | Val PSNR EMA | Val SSIM EMA | lr |
|---:|---:|---:|---:|---:|
| 1.000 | 30,456 | 28,549 | 0,8261 | 2,00e-4 |
| 2.000 | 30,833 | 29,223 | 0,8408 | 1,99e-4 |
| 5.000 | 31,165 | 31,122 | 0,8760 | 1,91e-4 |
| 10.000 | 31,345 | 31,367 | 0,8803 | 1,56e-4 |
| 15.000 | 31,401 | 31,442 | 0,8816 | 1,06e-4 |
| 20.000 | 31,457 | 31,474 | 0,8821 | 5,39e-5 |
| 25.000 | 31,479 | 31,484 | 0,8824 | 1,52e-5 |
| **28.000 (best)** | 31,486 | **31,4854** | 0,8824 | 3,33e-6 |
| 30.000 | 31,485 | 31,485 | 0,8824 | 1,00e-6 |

- **Vai trò của EMA:** EMA đi sau raw trong khoảng 5k bước đầu, do decay 0,999 làm nó bám chậm. Từ step 6k trở đi, EMA bằng hoặc cao hơn raw. Đến cuối run, raw và EMA chỉ chênh dưới 0,001 dB.
- **Bão hòa:** từ step 20k đến 30k chỉ tăng thêm 0,011 dB.
- **Loss L1 trên tập train:** giảm từ khoảng 0,0216 (step 100) xuống 0,0151–0,0156 (5.000 bước cuối).

---

## 6. Fine-tune 5k trên SwinIR (LR có suy giảm kiểu SPARNetHD)

Đo trên 256 ảnh val cố định, ghép cặp với cùng ảnh HR (`docs/PHASE_E_FINAL_REPORT.md`):

| Preset LR tổng hợp | E3 PSNR | 5k PSNR | 5k − E3 |
|---|---:|---:|---:|
| Track A bicubic | 31,7361 | 31,5085 | −0,2277 |
| SPARNetHD mild | 26,4245 | 27,9509 | +1,5264 |
| SPARNetHD medium | 24,7882 | 26,4533 | +1,6651 |
| SPARNetHD severe | 23,2581 | 24,7502 | +1,4921 |

Kết luận: đây là đánh đổi. Fine-tune tăng 1,5–1,7 dB trên LR bị suy giảm nặng nhưng mất 0,22 dB trên Track A sạch (val đầy đủ: 31,7442 → 31,5216). Checkpoint 5k **chưa** được đánh giá trên tập test.

---

## 7. Diễn giải mô hình (`interpretability/01`–`04`, chạy lại 28/11/2026)

Nhận xét đầy đủ nằm trong các ô "Nhận xét" của từng notebook. Hình được lưu ở `outputs/layer_inspection/<notebook>/`.

**FaceResUNet (notebook 03, ảnh val 4310):**
- Tỷ lệ năng lượng tần số cao (HF) theo layer: `head` 0,15 → `encoders.0` 0,20 → `encoders.1` 0,46 → `encoders.2` 0,68 → `downs.2` 0,81 → `bottleneck` 0,68 → các decoder 0,60 / 0,55 / 0,63 → `tail` 0,68.
- Skip so với decoder ở cùng độ phân giải: 256×256 từ 0,20 lên **0,63**; 128×128 từ 0,46 lên 0,55; 64×64 từ 0,68 xuống 0,60. Chi tiết tần số cao mới được sinh ra chủ yếu ở hai tầng decoder có độ phân giải cao.
- Độ lệch chuẩn của phần dư dự đoán (`tail`) là 0,030, ngang ResidualSmall (0,029) và SwinIR (0,032). Cả bốn model đều chưa tái tạo được sợi tóc mảnh.

**Thống kê kích hoạt trên 16 ảnh val (notebook 04):**

| Model | Std đặc trưng theo độ sâu | Tỷ lệ "tắt" của hàm kích hoạt |
|---|---|---|
| ResidualSmall | 0,08–0,09 (`head`) → 0,13–0,15 (`body.4–5`); \|max\| ≤ 2,2 | ReLU: 38,6–62,6 % (TB 54,5 %); PReLU: 69–79 % giá trị âm |
| FaceAttnSR | tương tự ResidualSmall | ReLU: 35,9–58,7 % (TB 50,7 %) |
| FaceSwinIR | 0,20 (`conv_first`) → 1,15 (`layers.3`) → 2,3 (`layers.4`) → **36,8** (`layers.5`, giá trị từ −565 đến +493), rồi về 0,25 sau `norm` + `conv_after_body` | GELU: 71–93 % giá trị âm (TB 80 %) |
| FaceResUNet | 0,18 (`head`) → 0,12–0,13 (encoder) → **0,27** (`bottleneck`) → 0,19 / 0,15 / 0,07 (decoder) → 0,031 (`tail`); \|max\| ≤ 3,2 | ReLU: 28,3–79,4 % (TB 56,8 %), cao nhất ở bottleneck (79 %); LeakyReLU: 34–81 % |

Không model nào có dead ReLU (không lớp nào gần 100 %). Riêng SwinIR có biên độ kích hoạt rất lớn ở RSTB cuối, cần lưu ý nếu suy luận bằng fp16 hoặc lượng tử hóa.

**Window attention của SwinIR (notebook 02, ảnh val 4310):**
- Entropy chuẩn hóa trung bình theo block: 0,77–0,93; khoảng cách attention trung bình 3,2–4,2 px.
- Theo độ sâu có dạng chữ U, tập trung nhất ở RSTB 2 (entropy 0,81).
- Chỉ vài head thể hiện chuyên môn hóa rõ (head 5 ở `L0.B1` và `L1.B0` có entropy khoảng 0,6).

---

## 8. Hạn chế cần ghi trong báo cáo

1. **Một seed (42) cho mọi run.** Chưa có độ lệch giữa các seed, nên mức chênh 0,01 dB giữa ResidualSmall và FaceAttnSR không đủ để kết luận.
2. **So sánh không cân bằng về chi phí tính toán:**
   - FaceResUNet nặng gấp khoảng 7,7 lần ResidualSmall về số tham số và khoảng 6,7 lần về GMAC.
   - SwinIR nặng gấp khoảng 27 lần về tham số và khoảng 18,5 lần về GMAC.
3. **Công thức huấn luyện khác nhau:**
   - FaceResUNet dùng warmup-cosine + EMA; hai CNN dùng lr cố định và không có EMA.
   - Với FaceResUNet, val raw ở step 30k (31,485) gần bằng EMA, nên EMA không phải nguồn gốc của mức chênh. Tuy nhiên, chưa tách được ảnh hưởng của lịch lr cosine.
   - E3 dừng ở 15 % của lịch cosine 200k bước.
4. **Track A là suy giảm tổng hợp.** Không có cặp LR–HR chụp thực, nên không có PSNR/SSIM trên ảnh thực (xem `eda/05`).
5. **Chưa đánh giá trên test:** fine-tune 5k và FaceResUNet trên các preset SPARNetHD.
6. **Hình diễn giải** (notebook 01–03) dựa trên một ảnh (val 4310); notebook 04 dùng 16 ảnh.

---

## 9. Vị trí file nguồn

| Loại | Đường dẫn |
|---|---|
| Checkpoint FaceResUNet | `runs/face_res_unet/best.pt` (SHA-256 `2587667e2708f7016f66611204212b9772e81f83c9d3e705c05c3e1d89fe3219`), `last.pt` |
| Log train | `runs/face_res_unet/train_metrics.jsonl`, `train_stdout.log` |
| Kết quả val/test + bootstrap | `runs/face_res_unet/eval/summary.json`, `val_metrics.csv`, `test_metrics.csv` |
| Script đánh giá | `runs/face_res_unet/eval/eval_res_unet.py` |
| Đường cong học | `runs/face_res_unet/eval/training_curves.png` |
| Hình diễn giải | `outputs/layer_inspection/01_…` đến `04_…` (PNG 300 dpi + CSV) |
| Kết quả test E4b (SwinIR và CNN) | `docs/DEVELOPMENT_HISTORY.md` (mục Phase E4b), `runs/phase_e4b_test/` (không có trên máy này) |
| Checkpoint fine-tune 5k | `runs/phase_e4_finetune_5k/` trên máy này chỉ là file con trỏ Git LFS (134 byte), chưa có trọng số thật |

Các thư mục `runs/` và `outputs/` không được đưa vào Git.
