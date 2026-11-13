# Deep Learning for Face Super-Resolution

Project mới, độc lập với `face_sr`, để so sánh các phương pháp khôi phục ảnh mặt đã crop và căn chỉnh ở cùng bài toán **RGB 128×128 → 512×512 (×4)**. Cách tổ chức thực nghiệm học từ project *Deep Learning for Motion Deblurring*: train các phương pháp trên cùng nguồn dữ liệu, đánh giá trên tập cùng miền và ngoài miền, đồng thời báo kích thước mô hình và chi phí chạy. Không coi số tham số bằng nhau là điều kiện bắt buộc để so sánh các **hệ thống**; cặp RRDBNet/RRDB-GAN giúp quan sát riêng tác động của quá trình train GAN trên cùng generator.

## Phạm vi phương pháp

| Phương pháp | Vai trò | Ghi chú |
| --- | --- | --- |
| Bicubic | Mốc không học | Cùng LR đầu vào với mọi mô hình |
| RRDBNet-x4 | CNN không GAN, ưu tiên tái tạo HR | Generator chuẩn 23 RRDB, khoảng 16,7M tham số |
| SwinIR-M-x4 (train trên ảnh mặt) | Transformer không GAN | Cấu hình SwinIR-M ×4 khoảng 11,9M tham số; train lại theo đầu vào 128×128 |
| RRDB-GAN-x4 | GAN trên cùng generator RRDBNet | Khoảng 16,7M tham số generator; báo riêng discriminator và chi phí train |
| HiFaceGAN-512 | GAN chuyên phục hồi ảnh mặt | Nhận LR 128×128 phóng bicubic lên khung 512×512; chỉ train dài sau pilot GPU |

HiFaceGAN dùng bản LR được phóng lên 512×512 theo giao thức của project; đây là **biến thể áp dụng HiFaceGAN cho 128→512**, không phải kết quả paper gốc. Tài liệu của tác giả ghi khoảng 70–90M tham số cho mô hình, chưa tách generator/discriminator; số chính xác phải đếm từ cấu hình đã triển khai. SPARNet gốc (16→128, ×8) và SPARNetHD không nằm trong bảng chính; GFPGAN pretrained chỉ có thể là tham khảo ngoài bảng train công bằng. Chỉ gọi RRDB-GAN là Real-ESRGAN nếu tái hiện đầy đủ recipe của paper.

**Tên SwinIR:** SwinIR gốc là mô hình phục hồi ảnh tổng quát, không có module chuyên nhận dạng khuôn mặt. Tên `FaceSwinIR` trong project `face_sr` chỉ là tên class nội bộ cho một bản chuyển thể: bỏ phép trừ RGB mean cố định, thêm đường cộng bicubic toàn cục và train trên ảnh mặt. Project mới dự kiến dùng cấu hình **SwinIR-M ×4 theo kiến trúc gốc**, train trên dữ liệu mặt; mọi khác biệt so với mã gốc phải được ghi và kiểm tra riêng. Không trình bày `FaceSwinIR` như một kiến trúc paper độc lập.

## Dữ liệu và trạng thái

- Pilot bắt đầu với CelebAMask-HQ train hiện có. Main train dự kiến: CelebAMask-HQ train + FFHQ train sau khi xác minh nguồn và trùng ảnh; cả bốn mô hình dùng cùng ảnh HR 512×512 và cùng LR 128×128. Ảnh và checkpoint nằm ngoài Git.
- Validation/test: split CelebAMask-HQ có sẵn; FFHQ tách theo ID trước khi train; Helen là tập ảnh mặt ngoài nguồn train nếu nhóm lấy được HR hợp lệ. Ảnh LR chụp thật chỉ đánh giá trực quan khi không có HR đúng cặp.
- Hiện máy đã có CelebAMask-HQ và manifest từ project cũ. **Chưa tìm thấy FFHQ cục bộ**, nên chưa thể khóa manifest kết hợp hoặc chạy full training.

Chi tiết các quyết định, chỉ số và gate thực nghiệm: [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md).

## Kiểm tra nguồn CelebAMask-HQ hiện có

```bash
python tools/audit_celeba.py \
  --manifest ../face_sr/data/splits/manifest.csv \
  --images-root ../face_sr/data/CelebAMask-HQ/CelebA-HQ-img
python -m tools.prepare_data \
  --celeba-manifest ../face_sr/data/splits/manifest.csv \
  --celeba-root ../face_sr/data/CelebAMask-HQ/CelebA-HQ-img \
  --output-dir data
python -m tools.freeze_benchmark \
  --manifest data/manifest.csv \
  --count 256 \
  --output benchmarks/celebahq_val_256.json
python -m unittest discover -s tests -v
```

Lệnh `prepare_data` ở trên tạo manifest **CelebA-only cho preflight**, được đánh dấu rõ trong `data/sources.json`. [Benchmark 256 ID](benchmarks/celebahq_val_256.json) chỉ dùng split `val` và được commit trước khi train. Khi có FFHQ đầy đủ, chạy lại với `--ffhq-root /path/to/ffhq` để tạo manifest kết hợp và tạo benchmark mới có tên khác; không ghi đè benchmark cũ. Benchmark hiện khóa **ID ảnh**, chưa khóa cặp LR 128/HR 512; cần tạo và kiểm tra cặp ảnh theo giao thức mới trước khi train. Chưa có lệnh train trong project mới cho tới khi các mô hình và giao thức dữ liệu được hiện thực, profile và kiểm chứng.

## Nguồn kiến trúc

- [SwinIR](https://github.com/JingyunLiang/SwinIR)
- [ESRGAN / RRDBNet](https://github.com/xinntao/ESRGAN)
- [Real-ESRGAN training](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/Training.md)
- [HiFaceGAN](https://github.com/Lotayou/Face-Renovation)
- [HiFaceGAN model card](https://lotayou.github.io/assets/ACM%20poster.pdf)
