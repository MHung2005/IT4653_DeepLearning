# Face-SR ×4 — tăng độ phân giải ảnh khuôn mặt

Đây là đồ án IT4653 về bài toán **khôi phục ảnh khuôn mặt độ phân giải thấp**. Hệ thống nhận một crop mặt 64×64 và tạo ảnh 256×256. Nhóm cài đặt, huấn luyện và so sánh bốn phương pháp:

1. **Bicubic** — nội suy cổ điển, không học tham số;
2. **ResidualSmall** — CNN phần dư nhỏ;
3. **FaceAttnSR** — CNN phần dư có spatial attention;
4. **SwinIR 30k (EMA)** — SwinIR-M ×4 được huấn luyện trên ảnh mặt.

Tên lớp `FaceSwinIR` trong mã chỉ có nghĩa là SwinIR được cấu hình và huấn luyện cho dữ liệu khuôn mặt; đây **không phải** tên một kiến trúc được công bố riêng. Bản **fine-tune 5k** tiếp tục từ trọng số EMA của SwinIR 30k bằng LR tổng hợp có blur, noise và JPEG để tăng độ bền với ảnh suy giảm.

- [Bắt đầu nhanh](docs/GETTING_STARTED.md)
- [Giải thích kiến trúc](docs/ARCHITECTURE.md)
- [Dữ liệu, huấn luyện và đánh giá](docs/TRAINING_AND_EVALUATION.md)
- [Bản đồ mã nguồn](docs/PROJECT_STRUCTURE.md)

Báo cáo bài tập lớn được nộp riêng.

## Kết quả chính

Giao thức test dùng 2.824 ảnh CelebAMask-HQ, tạo LR 64×64 bằng bicubic từ HR 256×256. PSNR/SSIM được tính trên RGB, bỏ biên 4 pixel.

| Phương pháp | PSNR (dB) | SSIM |
| --- | ---: | ---: |
| Bicubic | 28,4880 | 0,8241 |
| ResidualSmall 30k | 31,2664 | 0,8786 |
| FaceAttnSR 30k | 31,2564 | 0,8785 |
| **SwinIR 30k (EMA)** | **31,8298** | **0,8874** |

Trên benchmark validation 256 ảnh có blur/noise/JPEG tổng hợp, fine-tune 5k cao hơn SwinIR 30k từ **1,4921–1,6651 dB**. Đổi lại, nó thấp hơn **0,2277 dB** trên bicubic sạch. Vì ảnh LR chụp thật không có HR đúng cặp, dự án chỉ so sánh trực quan trên nhóm ảnh đó và không báo PSNR/SSIM giả.

## Chạy nhanh

Yêu cầu Python 3.10 trở lên:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

Sau khi cài Git LFS, tải ba checkpoint demo và chạy thử:

```bash
git lfs install
git lfs pull --include="runs/final_baseline/best.pt,runs/phase_e3_30k/best.pt,runs/phase_e4_finetune_5k/checkpoint_step_5000.pt"
python demo/phase_e_app.py --device cpu --headless-verify
python demo/phase_e_app.py --device cpu --port 7860
```

Mở `http://127.0.0.1:7860`. Chọn ảnh mặt đã crop, bấm **Phục hồi ảnh**, xem trước–sau rồi bấm **Tải ảnh PNG**. Ảnh 64×64 cho kết quả 256×256, còn ảnh 128×128 cho kết quả 512×512. Ứng dụng dùng bản Fine-tune 5k cho các ảnh mặt nhỏ.

Với ảnh rõ hoặc ảnh webcam có hai cạnh từ 256 px trở lên, nút đổi thành **Chạy thử với ảnh rõ**. Ứng dụng cắt vuông ở giữa, đưa ảnh về 256×256, tạo ảnh nhỏ rồi dùng SwinIR E3 để phục hồi. Mục **So sánh mô hình và điểm chất lượng** hiển thị Bicubic, ResidualSmall, hai bản SwinIR và PSNR khi có ảnh tham chiếu. Người dùng cần đặt mặt ở giữa ảnh vì ứng dụng chưa tự phát hiện hoặc căn chỉnh mặt.

Các checkpoint demo mặc định:

```text
runs/final_baseline/best.pt
runs/phase_e3_30k/best.pt
runs/phase_e4_finetune_5k/checkpoint_step_5000.pt
```

Dùng [danh mục checkpoint](docs/CHECKPOINTS.md) để tải các mốc train khác. Xem [GETTING_STARTED.md](docs/GETTING_STARTED.md) để chuẩn bị dữ liệu và chạy train.

## Cấu trúc ngắn gọn

```text
src/face_sr/
├── checkpoints.py       # lưu, nạp, kiểm tra và tìm checkpoint
├── training_setup.py    # dataset, resume/init EMA, AMP, seed worker
├── train.py             # vòng lặp train và CLI
├── inference.py         # tiền xử lý và suy luận
├── data/                # manifest, dataset và degradation
├── models/              # ResidualSmall, FaceAttnSR, SwinIR
└── metrics.py           # PSNR và SSIM
```

`configs/` chứa cấu hình, `demo/` chứa giao diện, `tools/` chứa script benchmark và đóng gói, còn `tests/` chứa các bài kiểm thử. Xem [PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) để biết vị trí từng phần.

## Phạm vi và giới hạn

- LR trong thí nghiệm định lượng là **LR tổng hợp**, không phải cặp camera LR–HR thật.
- Attention và transformer không thể tự suy ra đúng thông tin không còn trong ảnh quá mờ.
- SwinIR lớn hơn hai CNN, nên kết quả không phải so sánh tuyệt đối công bằng theo số tham số/compute.
- EMA là bản trung bình trượt của trọng số SwinIR khi train, không phải một kiến trúc khác.
- Dataset, log train và gallery ảnh thật được giữ ngoài Git theo [LICENSE_AND_DATA.md](LICENSE_AND_DATA.md).

## Nhóm thực hiện

Lớp 172901 — giảng viên Nguyễn Thị Kim Anh.

- Nguyễn Hùng Anh — 202416113
- Hoàng Trung Anh — 20235002
- Nguyễn Minh Khôi — 20235123
- Lê Mạnh Hùng — 20235096
