# Face-SR ×4 — tăng độ phân giải ảnh khuôn mặt

Đây là đồ án IT4653 về **khôi phục ảnh khuôn mặt độ phân giải thấp**. Trong thí nghiệm chính, hệ thống nhận ảnh mặt đã cắt 64×64 và tạo ảnh 256×256. Nhóm so sánh bốn kiến trúc học sâu và một bản tinh chỉnh với mốc nội suy Bicubic.

## Danh mục mô hình

| Tên trong báo cáo | Lớp trong mã nguồn | Mô tả |
| --- | --- | --- |
| **Small-ResNet** | `ResidualSmall` | CNN phần dư cỡ nhỏ, dùng làm mốc học sâu. |
| **SA-ResNet** | `FaceAttnSR` | Small-ResNet bổ sung cơ chế chú ý theo vị trí (spatial attention). |
| **ResUNet** | `FaceResUNet` | U-Net phần dư đa tỷ lệ, xử lý ảnh sau khi phóng Bicubic. |
| **SwinIR** | `FaceSwinIR` | SwinIR-M ×4 được huấn luyện trên ảnh mặt. |
| **SwinIR-FT** | `FaceSwinIR` | Tinh chỉnh thêm 5.000 bước từ EMA của SwinIR, với ảnh LR tổng hợp có mờ, nhiễu và nén JPEG. |

[Danh mục checkpoint](docs/CHECKPOINTS.md) ghi đường dẫn, bước huấn luyện, loại trọng số và dung lượng của từng bản. Bicubic là phép nội suy cố định nên không cần checkpoint.

- [Bắt đầu nhanh](docs/GETTING_STARTED.md)
- [Giải thích kiến trúc](docs/ARCHITECTURE.md)
- [Dữ liệu, huấn luyện và đánh giá](docs/TRAINING_AND_EVALUATION.md)
- [Bản đồ mã nguồn](docs/PROJECT_STRUCTURE.md)

Báo cáo bài tập lớn được nộp riêng.

## Kết quả chính

Giao thức test dùng 2.824 ảnh CelebAMask-HQ, tạo LR 64×64 bằng bicubic từ HR 256×256. PSNR/SSIM được tính trên RGB, bỏ biên 4 pixel.

| Phương pháp | Trọng số | PSNR (dB) | SSIM |
| --- | --- | ---: | ---: |
| Bicubic | — | 28,49 | 0,8241 |
| Small-ResNet | Raw | 31,27 | 0,8786 |
| SA-ResNet | Raw | 31,26 | 0,8785 |
| ResUNet | EMA | 31,57 | 0,8833 |
| **SwinIR** | **EMA** | **31,83** | **0,8874** |
| SwinIR-FT | EMA | 31,60 | 0,8832 |

Trên bộ 256 ảnh kiểm định có mờ, nhiễu và nén JPEG tổng hợp, **SwinIR-FT** cao hơn **SwinIR** từ **1,49 đến 1,67 dB** tùy mức suy giảm. Trên cùng 256 ảnh với đầu vào Bicubic sạch, SwinIR-FT thấp hơn **0,23 dB**. Nhóm so sánh trực quan trên ảnh LR chụp thật vì thiếu ảnh HR tham chiếu đúng cặp.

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

Mở `http://127.0.0.1:7860`. Chọn **Small-ResNet**, **SwinIR** hoặc **SwinIR-FT** rồi tải ảnh chân dung lên. Demo tự phục hồi ảnh khi chọn tệp hoặc đổi mô hình và cho tải kết quả dưới dạng PNG. Mặc định là **SwinIR-FT** khi có trọng số Real-ESRGAN, hoặc **SwinIR** khi chưa có.

Demo phóng ảnh lên tối đa 4 lần, giữ tỷ lệ ảnh và giới hạn cạnh dài đầu ra ở 1.024 px. **Small-ResNet** và **SwinIR** dùng ảnh đầu vào với cạnh dài tối đa 256 px. Chế độ **SwinIR-FT** xử lý toàn khung với cạnh dài đầu vào tối đa 1.024 px.

Các checkpoint demo mặc định:

```text
runs/final_baseline/best.pt
runs/phase_e3_30k/best.pt
runs/phase_e4_finetune_5k/checkpoint_step_5000.pt
```

Dùng [danh mục checkpoint](docs/CHECKPOINTS.md) để tải các mốc train khác. Xem [GETTING_STARTED.md](docs/GETTING_STARTED.md) để chuẩn bị dữ liệu và chạy train.

### Mô hình chạy khi chọn SwinIR-FT

Trong demo, lựa chọn **SwinIR-FT** chạy **Real-ESRGAN x4plus** trên toàn ảnh. **RetinaFace 10G** dò và căn chỉnh khuôn mặt theo chuẩn FFHQ 512×512 (tự dự phòng sang YuNet nếu chưa tải RetinaFace). CodeFormer dùng `w=0.5` và ghép mềm vùng mặt–tóc đã phục hồi vào ảnh Real-ESRGAN. Nếu CodeFormer chưa sẵn sàng hoặc chưa dò được mặt, demo trả ảnh Real-ESRGAN kèm thông báo. Các phép đo trong báo cáo vẫn dùng checkpoint SwinIR fine-tune 5.000 bước. Checkpoint này cũng được kiểm tra khi chạy `--headless-verify`.

Để bật chế độ kết hợp trên máy khác, cài OpenCV và ONNX Runtime rồi tải các file vào `runs/demo_models/`:

```bash
python -m pip install 'opencv-python-headless>=4.8,<5' onnxruntime
mkdir -p runs/demo_models
curl -fL https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
  -o runs/demo_models/RealESRGAN_x4plus.pth
curl -fL https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/codeformer.onnx \
  -o runs/demo_models/codeformer.onnx
curl -fL https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/retinaface_10g.onnx \
  -o runs/demo_models/retinaface_10g.onnx
python demo/phase_e_app.py --device cpu --headless-verify
python demo/phase_e_app.py --port 7860
```

Với NVIDIA CUDA, có thể cài `onnxruntime-gpu` thay cho `onnxruntime` và chạy demo với `--device cuda`. Các file mô hình được lưu ngoài Git. CodeFormer áp dụng giấy phép S-Lab 1.0 cho mục đích phi thương mại. [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) · [RRDBNet của BasicSR](https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/rrdbnet_arch.py) · [Giấy phép CodeFormer](https://github.com/sczhou/CodeFormer/blob/master/LICENSE) · [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)

## Cấu trúc ngắn gọn

```text
src/face_sr/
├── checkpoints.py       # lưu, nạp, kiểm tra và tìm checkpoint
├── training_setup.py    # dataset, resume/init EMA, AMP, seed worker
├── train.py             # vòng lặp train và CLI
├── inference.py         # tiền xử lý và suy luận
├── data/                # manifest, dataset và degradation
├── models/              # ResidualSmall, FaceAttnSR, FaceResUNet, FaceSwinIR
└── metrics.py           # PSNR và SSIM
```

`configs/` chứa cấu hình, `demo/` chứa giao diện, `tools/` chứa script benchmark và đóng gói, còn `tests/` chứa các bài kiểm thử. Xem [PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) để biết vị trí từng phần.

## Phạm vi và giới hạn

- LR trong thí nghiệm định lượng là **LR tổng hợp**, không phải cặp camera LR–HR thật.
- Attention và transformer không thể tự suy ra đúng thông tin không còn trong ảnh quá mờ.
- Các kiến trúc khác nhau về số tham số, chi phí tính toán và công thức huấn luyện.
- EMA là bản trung bình trượt của trọng số SwinIR khi train, không phải một kiến trúc khác.
- Dataset, log train và gallery ảnh thật được giữ ngoài Git theo [LICENSE_AND_DATA.md](LICENSE_AND_DATA.md).

## Nhóm thực hiện

Lớp 172901 — giảng viên Nguyễn Thị Kim Anh.

- Nguyễn Hùng Anh — 202416113
- Hoàng Trung Anh — 20235002
- Nguyễn Minh Khôi — 20235123
- Lê Mạnh Hùng — 20235096
