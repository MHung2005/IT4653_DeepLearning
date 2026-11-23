# Dữ liệu, huấn luyện và đánh giá

## 1. Dataset và split

Thí nghiệm chính dùng 30.000 ảnh CelebAMask-HQ. Manifest ánh xạ về partition CelebA gốc để tạo:

- train: 24.183 ảnh;
- validation: 2.993 ảnh;
- test: 2.824 ảnh.

Validation dùng để chọn checkpoint và điều chỉnh quyết định. Test chỉ dùng sau khi chốt mô hình. Không dùng test để chọn hyperparameter.

Chuẩn bị manifest bằng mapping/partition chính thức:

```bash
python tools/prepare_manifest.py \
  --images-root /path/to/CelebA-HQ-img \
  --mapping /path/to/CelebA-HQ-to-CelebA-mapping.txt \
  --partition /path/to/list_eval_partition.txt \
  --output data/splits
```

Nếu bỏ mapping và partition, script tạo split 80/10/10 theo ảnh. Split fallback không phải split CelebA chính thức và không đảm bảo identity-disjoint; không nên trộn kết quả của hai giao thức.

Sau đó sửa `data.images_root` và `data.manifests_root` trong config. Dataset và manifest cục bộ không được commit.

## 2. Hai chế độ tạo LR

### Track A — bicubic sạch

HR 256×256 được thu nhỏ bicubic xuống LR 64×64. Đây là giao thức dùng để so sánh bốn phương pháp trên test.

### SPARNetHD-style — suy giảm tổng hợp

Pipeline train robust lấy HR rồi lấy mẫu ngẫu nhiên blur, resize trung gian, noise cảm biến và JPEG. Tên “SPARNetHD-style” mô tả ý tưởng mô phỏng suy giảm; dữ liệu vẫn là LR tổng hợp, không phải cặp camera LR–HR thật.

Validation chuẩn vẫn dùng Track A. Benchmark robustness riêng dùng bốn preset cố định: Track A, mild, medium và severe. Seed và 256 image ID được đóng băng để mọi checkpoint nhận đúng cùng đầu vào.

## 3. Train từ đầu

Ví dụ train CNN:

```bash
python -m face_sr.train \
  --config configs/final_baseline.yaml \
  --checkpoint-dir runs/final_baseline
```

Ví dụ train SwinIR:

```bash
python -m face_sr.train \
  --config configs/face_swinir.yaml \
  --checkpoint-dir runs/face_swinir
```

Config quyết định model, số bước, batch size, optimizer, scheduler, EMA, AMP và khoảng validation/checkpoint.

## 4. `--resume` khác `--init-ema`

Tiếp tục đúng run đang bị ngắt:

```bash
python -m face_sr.train \
  --config configs/face_swinir_sparnethd_finetune.yaml \
  --resume runs/finetune/last.pt \
  --checkpoint-dir runs/finetune
```

`--resume` khôi phục model, EMA, optimizer, scheduler, step và best metric.

Bắt đầu fine-tune mới từ EMA của một run cũ:

```bash
python -m face_sr.train \
  --config configs/face_swinir_sparnethd_finetune.yaml \
  --init-ema runs/phase_e3_30k/best.pt \
  --checkpoint-dir runs/sparnethd_finetune
```

`--init-ema` chỉ lấy EMA weights; optimizer, scheduler và step bắt đầu lại từ 0. Hai cờ không được dùng cùng nhau.

## 5. Checkpoint contract

Checkpoint train đầy đủ chứa tối thiểu:

- `model_state_dict`;
- `optimizer_state_dict`;
- `scheduler_state_dict`;
- `step`, config và seed;
- manifest checksum;
- best/last validation metric;
- `ema_state_dict` nếu run bật EMA.

`best.pt` là checkpoint có validation PSNR tốt nhất; `last.pt` là trạng thái mới nhất để resume. Không dùng `best.pt` thay cho `last.pt` khi mục tiêu là tiếp tục chính xác run.

## 6. PSNR và SSIM

Sai số bình phương trung bình:

\[
MSE=\frac{1}{N}\sum_i(I_i-K_i)^2.
\]

Với ảnh chuẩn hóa trong `[0,1]`:

\[
PSNR=10\log_{10}\frac{1}{MSE}.
\]

PSNR cao hơn nghĩa là gần HR hơn theo pixel, nhưng không đảm bảo ảnh trông tự nhiên hơn.

SSIM so sánh luminance, contrast và structure trong các cửa sổ cục bộ. SSIM gần 1 thường biểu thị cấu trúc giống HR hơn. Cả hai metric cần HR đúng cặp; tuyệt đối không tính chúng giữa ảnh LR chụp thật và một ảnh “tham chiếu” không đồng bộ.

Giao thức của dự án: RGB, `data_range=1.0`, `crop_border=4`, trung bình trên từng ảnh rồi trên toàn split.

## 7. Tái lập và provenance

- Lưu SHA-256 manifest và checkpoint trong báo cáo chạy.
- Ghi rõ raw hay EMA weights.
- Giữ nguyên seed và danh sách ID của benchmark.
- Khi resume sau gián đoạn, model/EMA/optimizer/scheduler được khôi phục; thứ tự DataLoader augmentation không bảo đảm bit-exact vì sampler state không được lưu.
- Giữ dataset và artifact phát sinh ngoài Git. Xem [danh mục checkpoint](CHECKPOINTS.md) để tải các mốc của nhóm qua Git LFS.

