# Deep Learning for Face Super-Resolution

Project thực nghiệm **ảnh mặt đã căn chỉnh, LR 128×128 → HR 512×512**. Mục tiêu là so sánh các kiến trúc thiết kế riêng cho ảnh mặt trên cùng dữ liệu và cùng phép đánh giá. Đây là biến thể của project, không phải tái hiện nguyên cấu hình các paper.

## Trạng thái thực tế

| Thành phần | Trạng thái |
| --- | --- |
| CelebAMask-HQ | 30.000 ảnh nguồn; manifest: 24.183 train, 2.993 val, 2.824 test |
| Cặp LR/HR | Đã tạo đủ 30.000 cặp PNG; HR 512 từ ảnh 1024, LR 128 từ HR bằng Pillow bicubic |
| Benchmark | 256 ID validation cố định tại [benchmarks/celebahq_val_256.json](benchmarks/celebahq_val_256.json) |
| Bicubic | Đã đánh giá 256 ảnh: PSNR RGB 31,0648 dB; SSIM RGB 0,84735; crop 4 px |
| SPARNet-x4-L1 | 5.000 bước trên Modal T4: PSNR 27,4366 dB; SSIM 0,75116; VRAM đỉnh 8,93 GiB |
| HiFaceGAN-x4-L1 | 5.000 bước trên Modal T4: PSNR 19,4549 dB; SSIM 0,74123; VRAM đỉnh 14,21 GiB |
| PSFRGAN, SPARNetHD | Đã rà soát mã nguồn; chưa tích hợp/huấn luyện trên giao thức này |

Hai checkpoint 5.000 bước mới thấy khoảng 21% của 24.183 ảnh train; cả hai còn thấp hơn bicubic, nên **không dùng các điểm này làm kết luận cuối về kiến trúc**. Checkpoint và CSV từng ảnh nằm trong Modal volume `face-sr-runs-v2`, thư mục `deep_learning_face_sr/celebahq_l1_pilot_v2`; bản so sánh đã tải về `runs/modal_comparison_step5000.json`. Lượt tiếp theo chạy đến 25.000 bước (xấp xỉ 1,03 epoch) và sẽ đánh giá trên cùng 256 ảnh. Hai generator mới dùng L1, chưa dùng recipe GAN đầy đủ của paper. SPARNet gốc công bố ở bài toán 16→128 ×8. Xem [rà soát mô hình](docs/FACE_MODEL_REVIEW.md) và [giao thức](docs/EXPERIMENT_PROTOCOL.md).

## Chạy cục bộ

Máy hiện tại không có CUDA khả dụng cho PyTorch. Các lệnh sau tái tạo cặp ảnh từ bộ CelebAMask-HQ mà người dùng đã có:

```bash
python -m tools.build_pairs --manifest data/manifest.csv --sources data/sources.json \
  --output-dir data/pairs_celebahq_128_512_v1 --workers 4
python -m tools.build_pairs --manifest data/manifest.csv --sources data/sources.json \
  --benchmark benchmarks/celebahq_val_256.json \
  --output-dir data/benchmarks/celebahq_val_256_pairs --workers 4
python -m tools.evaluate --pairs data/benchmarks/celebahq_val_256_pairs \
  --method bicubic --output runs/bicubic_val256.csv
python -m unittest discover -s tests -v
```

`data/`, `runs/`, `artifacts/`, `external/` nằm ngoài Git. Manifest ghi checksum SHA-256 của từng ảnh nguồn và cặp ảnh; `recipe.json` khóa kích thước, thuật toán resize và phiên bản Pillow.

## Kaggle T4

[Notebook pilot](kaggle/Face_SR_Pilot.ipynb) dùng một GPU T4 để tạo 256 cặp validation, train 200 bước cho mỗi generator SPARNet-x4 và HiFaceGAN-x4 từ ảnh nguồn JPEG đọc trực tiếp, rồi đánh giá trên benchmark. Nó không cần lưu 30.000 cặp PNG (~10 GB) trong phiên Kaggle. Mã nguồn được nhúng sẵn trong notebook, không có ảnh mặt. Tạo lại notebook khi code thay đổi bằng:

```bash
python -m tools.package_code
python -m tools.make_kaggle_notebook
```

Notebook chỉ cần một input dữ liệu: thư mục ảnh `CelebA-HQ-img` chứa `0.jpg` đến `29999.jpg` mà tài khoản Kaggle của bạn có quyền sử dụng. Không cần upload mask, annotation, cặp LR/HR hoặc ZIP mã nguồn. Notebook đối chiếu checksum của 256 cặp validation với benchmark đã khóa; nó chưa đối chiếu hash từng ảnh train. Nếu không tìm thấy đúng thư mục ảnh, kiểm tra cấu trúc Kaggle Dataset trước khi chạy train. [Điều kiện CelebAMask-HQ của tác giả](https://github.com/switchablenorms/CelebAMask-HQ#dataset-agreement) hạn chế sao chép và phân phối tập ảnh; không xuất bản lại bộ ảnh dưới một Kaggle Dataset công khai. Trên Modal T4 với dữ liệu thật và batch 1, SPARNet 128/10 dùng 8,84 GiB, HiFaceGAN `ngf=48` dùng 13,62 GiB VRAM đỉnh.

Chạy lại sau khi chọn cấu hình/checkpoint; test split chỉ dùng ở bước báo cáo cuối. T4 thứ hai trong Kaggle T4×2 có VRAM riêng; notebook hiện dùng một GPU.

## Mã nguồn các mô hình

Các revision chính thức được khóa trong [tools/fetch_upstreams.py](tools/fetch_upstreams.py). `tools/package_code.py` đóng gói các tệp generator cần thiết và license CC BY-NC-SA 4.0 của tác giả. Cấu hình, bước train, checkpoint và kết quả đánh giá phải được lưu cùng nhau; không gán điểm bicubic hoặc một pilot ngắn thành kết quả paper gốc.
