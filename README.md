# Deep Learning for Face Super-Resolution

Project mới, độc lập với `face_sr`, để so sánh các phương pháp khôi phục ảnh mặt ở cùng bài toán **RGB 64×64 → 256×256 (×4)**. Cách tổ chức thực nghiệm học từ project *Deep Learning for Motion Deblurring*: train các phương pháp trên cùng nguồn dữ liệu, đánh giá trên tập cùng miền và ngoài miền, đồng thời báo kích thước mô hình và chi phí chạy. Không coi số tham số bằng nhau là điều kiện bắt buộc để so sánh các **hệ thống**; thí nghiệm cô lập tác dụng của attention hoặc GAN cần cặp đối chứng riêng.

## Phạm vi phương pháp

| Phương pháp | Vai trò | Ghi chú |
| --- | --- | --- |
| Bicubic | Mốc không học | Cùng LR đầu vào với mọi mô hình |
| SPARNet-x4 | CNN chú ý không gian chuyên ảnh mặt | **Điều chỉnh ×4** từ SPARNet gốc ×8, không gọi là bản tái hiện nguyên văn |
| FaceSwinIR-x4 | Transformer, không GAN | Cấu hình 11,9M từ project trước được kiểm tra lại trong project này |
| SRGAN-x4 | GAN với residual generator | Huấn luyện trên cùng dữ liệu ảnh mặt |
| RRDB-GAN-x4 | GAN với RRDB generator | Dùng kiến trúc RRDB; chỉ gọi là Real-ESRGAN nếu thực sự tái hiện đầy đủ recipe của paper |

HiFaceGAN, SPARNetHD và GFPGAN gốc nhắm đến phục hồi mặt căn chỉnh 512×512, nên không đưa checkpoint công bố của chúng vào bảng chính 64→256. Có thể trình bày riêng như tham khảo trực quan.

## Dữ liệu và trạng thái

- Main train dự kiến: CelebAMask-HQ train + FFHQ train; cả bốn mô hình dùng cùng tập và cùng cách tạo LR. Ảnh và checkpoint nằm ngoài Git.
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

Lệnh `prepare_data` ở trên tạo manifest **CelebA-only cho preflight**, được đánh dấu rõ trong `data/sources.json`. [Benchmark 256 ID](benchmarks/celebahq_val_256.json) chỉ dùng split `val` và được commit trước khi train. Khi có FFHQ đầy đủ, chạy lại với `--ffhq-root /path/to/ffhq` để tạo manifest kết hợp và tạo benchmark mới có tên khác; không ghi đè benchmark cũ. Chưa có lệnh train trong project mới cho tới khi các mô hình và giao thức dữ liệu được hiện thực, profile và kiểm chứng.

## Nguồn kiến trúc

- [SPARNet](https://github.com/chaofengc/Face-SPARNet)
- [SwinIR](https://github.com/JingyunLiang/SwinIR)
- [SRGAN](https://arxiv.org/abs/1609.04802)
- [ESRGAN / RRDB](https://github.com/xinntao/ESRGAN)
- [Real-ESRGAN training](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/Training.md)
