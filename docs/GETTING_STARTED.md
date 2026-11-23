# Bắt đầu với Face-SR

Tài liệu này dành cho người muốn chạy test, demo hoặc một smoke train mà chưa cần đọc toàn bộ báo cáo.

## 1. Cài môi trường

Yêu cầu Python 3.10 trở lên. PyTorch có thể cần lệnh cài riêng nếu máy dùng CUDA; xem hướng dẫn chính thức của PyTorch để chọn đúng phiên bản.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Kiểm tra package và toàn bộ test:

```bash
python -c "import face_sr; print('face_sr import OK')"
python -m pytest -q
```

Các test dùng fixture tổng hợp, không cần tải CelebAMask-HQ.

## 2. Chạy demo

Demo cuối nằm ở `demo/phase_e_app.py`. Ba checkpoint mặc định là:

```text
runs/final_baseline/best.pt
runs/phase_e3_30k/best.pt
runs/phase_e4_finetune_5k/checkpoint_step_5000.pt
```

Đầu tiên chạy kiểm tra không mở trình duyệt:

```bash
python demo/phase_e_app.py --device cpu --headless-verify
```

Nếu thành công, mở giao diện:

```bash
python demo/phase_e_app.py --device cpu --port 7860
```

Truy cập `http://127.0.0.1:7860`. Nếu máy có CUDA và PyTorch nhận GPU, có thể bỏ `--device cpu`.

### Ảnh nào hợp lệ?

- **64×64:** LR chuẩn của bài toán, xuất 256×256.
- **128×128:** demo suy luận ở kích thước lớn hơn, xuất 512×512. Đây không phải giao thức đánh giá chính trong báo cáo.
- **Ảnh từ 256×256:** được xem là HR; ảnh chữ nhật hoặc ảnh chụp webcam được crop vuông ở giữa, resize về 256×256, rồi demo tạo LR bằng Track A. Do đó có thể tính PSNR cho pipeline mô phỏng này.

Ảnh LR thật không có HR sẽ **không** được tính PSNR. Demo không tự tìm hoặc căn chỉnh khuôn mặt; khi dùng webcam hãy đặt mặt ở giữa khung hình.

## 3. Smoke train không cần dataset

Lệnh sau kiểm tra đường đi từ dataset fixture đến train, validation và checkpoint:

```bash
python -m face_sr.train \
  --config configs/face_swinir_tiny.yaml \
  --synthetic \
  --steps 20 \
  --checkpoint-dir runs/smoke_local
```

Không dùng số liệu từ smoke train để báo cáo chất lượng mô hình.

## 4. Lỗi thường gặp

### `ModuleNotFoundError: face_sr`

Bạn chưa cài project ở chế độ editable hoặc đang dùng nhầm Python:

```bash
python -m pip install -e '.[dev]'
which python       # Windows: where python
```

### Thiếu checkpoint

Nếu file `.pt` còn là con trỏ Git LFS, hãy dùng lệnh tải ba checkpoint ở [README](../README.md). Có thể dùng gói demo của nhóm với các file nằm đúng đường dẫn ở mục 2. Xem [danh mục checkpoint](CHECKPOINTS.md) để tìm các mốc train khác.

### CPU chạy chậm

SwinIR có khoảng 11,9 triệu tham số và attention theo cửa sổ. Suy luận CPU chạy được nhưng chậm hơn hai CNN; đây là hành vi bình thường.

## 5. Đọc tiếp

- [ARCHITECTURE.md](ARCHITECTURE.md): mô hình làm gì và vì sao dùng EMA.
- [TRAINING_AND_EVALUATION.md](TRAINING_AND_EVALUATION.md): chuẩn bị dữ liệu, train và metric.
- [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md): vị trí code cần sửa.

