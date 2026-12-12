# Bản đồ mã nguồn

Tài liệu này trả lời hai câu hỏi: “logic nằm ở đâu?” và “sửa chỗ nào mà không làm vỡ phần khác?”.

## Package chính

```text
src/face_sr/
├── config.py             # default config, merge YAML, validation
├── checkpoints.py        # lưu checkpoint an toàn, checksum, chọn raw/EMA và tìm bản resume
├── training_setup.py     # dataset setup, init/resume, AMP, worker seed
├── train.py              # train_steps và CLI python -m face_sr.train
├── inference.py          # chuẩn bị ảnh, chạy mô hình và xuất ảnh đối chiếu
├── ema.py                # ModelEMA
├── optim.py              # Adam và warmup-cosine scheduler
├── losses.py             # L1 loss
├── metrics.py            # chuẩn bị ảnh và tính PSNR/SSIM theo lô
├── data/
│   ├── dataset.py        # FaceSRDataset
│   ├── degrade.py        # Track A và SPARNetHD-style degradation
│   └── manifest.py       # schema/split/checksum
├── eval/                 # benchmark selection và bootstrap helpers
├── interpret/            # forward hook, thống kê, hình cho notebook diễn giải layer
└── models/
    ├── registry.py       # build_model(config)
    ├── blocks.py         # ResidualBlock có spatial attention tùy chọn
    ├── residual_sr.py    # ResidualSmall; FaceAttnSR = ResidualSmall(attention=True)
    ├── res_unet.py       # FaceResUNet (pre-upsampling residual U-Net)
    └── swinir.py         # SwinIR/RSTB/window attention
```

`train.py` re-export các helper checkpoint/setup để script cũ vẫn tương thích. Code mới nên import trực tiếp từ `face_sr.checkpoints` hoặc `face_sr.training_setup`.

Ở mỗi mốc lưu định kỳ, vòng lặp huấn luyện ghi `checkpoint_step_<step>.pt` rồi cập nhật `last.pt` từ cùng bản ghi. Cả hai đường dẫn chỉ nhận tệp mới sau khi ghi xong. Khi một chỗ cần cả hai chỉ số, dùng `calculate_psnr_ssim` để xử lý phần cắt biên và chặn giá trị ảnh một lần.

## Thư mục cấp repository

- `configs/`: cấu hình YAML có thể tái lập từng run.
- `demo/phase_e_app.py`: demo cuối; `demo/app.py`: demo MVP cũ được giữ để đối chiếu.
- `tools/`: script một mục đích cho manifest, benchmark, Modal và đóng gói.
- `tests/`: unit/integration test chạy không cần dataset thật.
- `docs/`: tài liệu vận hành và giải thích.
- `data/`, `runs/`, `submission/`: artifact cục bộ, mặc định không theo dõi bởi Git.

## Quy tắc khi sửa

1. Thay model: cập nhật class trong `models/`, registry, config validation và test shape/reload.
2. Thay degradation: giữ validation Track A nếu muốn so sánh với kết quả cũ; thêm test determinism.
3. Thay checkpoint schema: giữ khả năng đọc checkpoint cũ hoặc ghi migration rõ ràng.
4. Thay metric: ghi rõ color space, border crop, data range và aggregation.
5. Không viết logic thí nghiệm mới trực tiếp vào demo.

## Kiểm tra trước commit

```bash
python -m pytest -q
git diff --check
python demo/phase_e_app.py --device cpu --headless-verify  # khi có checkpoint
```

Nếu sửa LaTeX, build lại PDF và kiểm tra trực quan các trang có bảng/hình thay đổi. Nếu sửa checkpoint hoặc dataset path, kiểm tra `.gitignore` trước khi stage.

