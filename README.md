# Face-SR: tăng độ phân giải ảnh khuôn mặt ×4

Đồ án IT4653 của nhóm xây dựng hệ thống phóng crop mặt từ LR 64×64 lên 256×256 và so sánh Bicubic, CNN phần dư (ResidualSmall), CNN có spatial attention (FaceAttnSR), và FaceSwinIR. Mô hình FaceSwinIR E3 học trên LR bicubic; bản fine-tune 5k học thêm từ LR tổng hợp có blur, noise và JPEG. [Báo cáo PDF](reports/IT4653_FaceSR_Report.pdf) giải thích bài toán, kiến trúc, chỉ số và kết quả bằng tiếng Việt.

## Thử demo từ gói nộp

Giải nén `face_sr_demo_<commit>.zip`, vào thư mục `face_sr/`, rồi chạy:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e '.[dev]'
python demo/phase_e_app.py --device cpu --headless-verify
python demo/phase_e_app.py --device cpu --port 7860
```

Mở `http://127.0.0.1:7860`. Bấm ảnh mẫu CC0 kèm gói để thử ngay: có một ảnh HR 256×256 và một ảnh LR 64×64 được thu nhỏ từ chính ảnh đó bằng Track A. Ảnh HR cho phép demo tạo LR và tính PSNR; khi chọn ảnh LR, demo không dùng HR ẩn và không hiển thị PSNR. Bạn cũng có thể đưa ảnh mặt đã crop LR 64×64, LR 128×128 hoặc HR vuông từ 256×256. Demo không tự phát hiện/căn chỉnh khuôn mặt. Gói mã nguồn `face_sr_source_<commit>.zip` không có checkpoint; dùng gói demo để suy luận. [Hướng dẫn gói nộp](SUBMISSION.md) ghi rõ nội dung ZIP và yêu cầu máy.

## Kết quả đã chốt

| Giao thức | Phương pháp | PSNR | SSIM |
| --- | --- | ---: | ---: |
| Test CelebAMask-HQ, LR bicubic tổng hợp, 2.824 ảnh | Bicubic | 28,4880 dB | 0,8241 |
| Cùng test | ResidualSmall 30k | 31,2664 dB | 0,8786 |
| Cùng test | FaceAttnSR 30k | 31,2564 dB | 0,8785 |
| Cùng test | FaceSwinIR E3 EMA 30k | **31,8298 dB** | **0,8874** |

Trên 256 ảnh validation với cùng HR và ba mức LR tổng hợp có blur/noise/JPEG, fine-tune 5k cao hơn E3 từ **1,4921 đến 1,6651 dB**. Trên bicubic sạch, fine-tune thấp hơn E3 **0,2277 dB**. Đây là đánh đổi giữa độ bền với suy giảm mô phỏng và chất lượng trên bicubic sạch. Kết quả test ở bảng trên không bao gồm fine-tune 5k. FaceSwinIR lớn hơn CNN nhiều, nên chênh lệch giữa hai mô hình không tách riêng được ảnh hưởng của attention khỏi số tham số và compute.

Ảnh LR chụp thật trong gallery không có HR đúng cặp. Nhóm chỉ đánh giá trực quan, không báo PSNR/SSIM hay tỷ lệ thắng trên ảnh thật; những ảnh quá mờ vẫn khó phục hồi đúng. Xem [báo cáo cuối](reports/IT4653_FaceSR_Report.pdf) và [tổng kết Phase E](docs/PHASE_E_FINAL_REPORT.md) để biết giao thức, hình minh họa và giới hạn.

## Cấu trúc và kiểm tra mã

- `src/face_sr/`: dữ liệu, ba kiến trúc, huấn luyện, suy luận và metric.
- `configs/`: cấu hình huấn luyện; `demo/phase_e_app.py`: demo cuối; `demo/app.py`: demo MVP cũ.
- `reports/`: nguồn LaTeX, hình và PDF; `tests/`: kiểm thử; `tools/`: các script benchmark và đóng gói.
- `demo/examples/`: hai ảnh CC0 dùng để thử giao diện, không phải tập đánh giá.

Sau khi cài `pip install -e '.[dev]'`, chạy `python -m pytest -q` để kiểm tra code; bộ test không cần CelebAMask-HQ. Dataset, checkpoint trung gian và gallery ảnh chụp thật không nằm trong Git. Muốn tái tạo các số liệu, xem [hướng dẫn dữ liệu](LICENSE_AND_DATA.md), [kế hoạch MVP](IMPLEMENTATION_PLAN.md) và [nhật ký kỹ thuật](docs/DEVELOPMENT_HISTORY.md). Việc train lại có thể khác một ít do thứ tự dữ liệu và tính ngẫu nhiên trên GPU.
