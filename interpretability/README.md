# Diễn giải mô hình theo từng layer

Bốn notebook khảo sát **mỗi layer đã học được gì** khi một ảnh mặt thật đi qua quá trình suy luận:

| Notebook | Nội dung |
| --- | --- |
| `01_cnn_residual_vs_attention.ipynb` | ResidualSmall và FaceAttnSR: feature map, vùng kích hoạt, mặt nạ spatial attention |
| `02_swinir_features_and_window_attention.ipynb` | SwinIR 30k (EMA): đặc trưng theo RSTB, attention của từng pixel truy vấn, entropy/khoảng cách theo head |
| `03_res_unet_encoder_decoder.ipynb` | FaceResUNet: encoder → bottleneck 32×32 → decoder, so sánh skip với decoder |
| `04_activation_statistics_across_models.ipynb` | Mean/Std/Min/Max, tỷ lệ tắt, histogram, boxplot qua nhiều ảnh val |

## Chạy

Cần checkpoint đã train (không có trong Git). Đường dẫn mặc định: `runs/final_baseline/best.pt`, `runs/final_attention/best.pt`, `runs/phase_e3_30k/best.pt`, `runs/face_res_unet/best.pt`. Thiếu checkpoint thì notebook **dừng và báo lỗi**; không có chế độ trọng số ngẫu nhiên.

```bash
python -m pip install -e '.[dev,analysis]'
jupyter lab interpretability/
```

Biến môi trường:
- `FACE_SR_RUNS_DIR`: thư mục chứa checkpoint, nếu không phải `runs/`;
- `FACE_SR_LAYER_OUTPUT_DIR`: nơi lưu hình (mặc định `outputs/layer_inspection/`);
- `FACE_SR_STATS_IMAGES`: số ảnh val cho notebook 04 (mặc định 16).

Ảnh lấy từ split **val** chính thức (`data/splits/manifest.csv`), suy giảm Track A. Hình lưu dạng `NN_<tên>.png` ở 300 dpi, kèm CSV thống kê.

## Mã nguồn

Logic nằm trong `src/face_sr/interpret/` và có test (`tests/test_interpretability.py`): forward hook không xâm lấn (luôn gỡ trong `finally`), reshape token của SwinIR, roll ngược cửa sổ shifted khi vẽ attention, thống kê tích lũy. Notebook được sinh lại bằng:

```bash
python tools/build_layer_inspection_notebooks.py
```

Các ô Markdown "Nhận xét" giải thích hình đo gì và cách đọc. Ở cả bốn notebook, các nhận xét đã được viết từ lần chạy với checkpoint thật (ảnh val 4310; 16 ảnh val cho notebook 04; FaceResUNet dùng `runs/face_res_unet/best.pt`, EMA, step 28000), lưu trong các hằng `*_NOTES` và các ô tương ứng của file sinh; đổi checkpoint hoặc ảnh thì phải viết lại.
