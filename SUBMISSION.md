# Hướng dẫn gói nộp Face-SR

## Hai tệp ZIP

- `face_sr_source_<commit>.zip`: mã nguồn, cấu hình, test và giấy phép. Không chứa dataset hay checkpoint.
- `face_sr_demo_<commit>.zip`: cùng mã nguồn và ba checkpoint cần cho demo E3/5k. Gói có sẵn hai ảnh mẫu CC0 trong `demo/examples/` để tải lên kiểm tra thủ công sau khi cài thư viện Python.

Báo cáo PDF được nộp riêng với hai gói ZIP.

Mỗi ZIP có một thư mục gốc `face_sr/` và `PACKAGE_MANIFEST.json` ghi commit, danh sách tệp, kích thước và SHA-256. Tạo lại bằng:

```bash
python tools/package_submission.py
python tools/package_submission.py --with-weights
```

Hai ZIP được ghi vào `submission/` (ngoài Git). Không tạo gói từ worktree có thay đổi chưa commit.
Trước khi gửi, chọn **cặp ZIP có cùng mã commit mới nhất** trong tên. Mã commit trong `PACKAGE_MANIFEST.json` phải khớp tên ZIP. Gửi PDF riêng và đối chiếu số liệu với phiên bản mã đã đóng gói.

## Chạy gói demo trên máy khác

Giải nén `face_sr_demo_<commit>.zip`, mở terminal tại thư mục `face_sr/`, rồi chạy:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e '.[dev]'
python demo/phase_e_app.py --device cpu --headless-verify
python demo/phase_e_app.py --device cpu --port 7860
```

Mở `http://127.0.0.1:7860`. Tải ảnh khuôn mặt đã crop 64×64 hoặc 128×128 (LR thật) hay ảnh HR/webcam có cả hai cạnh từ 256 px trở lên (ảnh chữ nhật tự crop vuông ở giữa rồi resize về 256×256 để tạo LR Track A). Demo không tự phát hiện/căn chỉnh mặt. CPU chạy được nhưng ảnh 128×128 có thể mất vài giây. Nếu có CUDA và PyTorch tương thích, bỏ `--device cpu` để dùng GPU. Chạy `python -m pytest -q` để kiểm tra mã nguồn; bộ test không cần dataset CelebAMask-HQ.

Hai ảnh trong [`demo/examples/`](demo/examples/README.md) có thể tải lên để kiểm tra thủ công. Ảnh HR 256×256 cho phép tính PSNR. Với ảnh LR 64×64, demo để trống phần PSNR vì thiếu HR đối chiếu. Hai ảnh chỉ dùng để thử giao diện.

Trong môi trường nghiệm thu của nhóm: Python 3.13, torch 2.6.0, torchvision 0.21.0, Gradio 6.9.0, Pillow 10.4.0. `pyproject.toml` ghi các yêu cầu tối thiểu; khi cài trên máy khác cần một cặp torch/torchvision tương thích với hệ điều hành và GPU của máy đó.

## Nội dung được cố ý để ngoài gói

Ảnh CelebAMask-HQ, ảnh WIDER FACE, gallery tạo từ ảnh thật, log train, toàn bộ `runs/` khác và dữ liệu cá nhân của máy nhóm không được đóng gói. Chỉ ba checkpoint sau nằm trong gói demo:

1. `runs/final_baseline/best.pt` — ResidualSmall 30k raw, SHA-256 `51a767f2a8189666ce40198ce63bf557a991f183aabe917e64bc699265b69f66`
2. `runs/phase_e3_30k/best.pt` — FaceSwinIR 30k EMA, SHA-256 `40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323`
3. `runs/phase_e4_finetune_5k/checkpoint_step_5000.pt` — FaceSwinIR fine-tune 5k EMA, SHA-256 `7b8ef3632ffc71337b7bd7c5763b41d32c970703af7968d039fb0bc1ab3a08da`

Không cần dataset để chạy demo trên ảnh người chấm cung cấp. Để tái tạo [kết quả đánh giá PSNR/SSIM](docs/PHASE_E_FINAL_REPORT.md), chuẩn bị CelebAMask-HQ theo [hướng dẫn dữ liệu](LICENSE_AND_DATA.md).
