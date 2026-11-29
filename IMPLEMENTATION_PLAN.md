# FaceAttnSR — kế hoạch triển khai gọn để train và demo

**Phiên bản:** 2.0 (MVP cho đồ án môn học)
**Bài toán:** ảnh mặt đã crop/căn chỉnh, RGB `64×64 → 256×256` (phóng đại ×4).
**Mục tiêu:** nhóm tự train được mô hình, so sánh attention với cùng backbone không attention trên ảnh mặt thật, và chạy được demo trước cô.

Kế hoạch này thay thế bản v1.2 vốn yêu cầu nhiều mô hình, metric và hạ tầng thực nghiệm trước khi có sản phẩm trình diễn. Đây là kế hoạch, **không phải báo cáo rằng các bước bên dưới đã chạy thành công**.

## 1. Câu hỏi và phạm vi

**Câu hỏi:** Với cùng dữ liệu và lịch train, việc thêm spatial attention đơn giản vào residual CNN nhỏ có giúp cải thiện Face SR ×4 không?

Spatial attention cho Face SR đã được nghiên cứu trong [SPARNet](https://github.com/chaofengc/Face-SPARNet). Nhóm triển khai một biến thể gọn để học và đánh giá; không tuyên bố phát minh cơ chế attention mới hoặc tái hiện chính xác SPARNet.

### Ba đầu ra bắt buộc

1. **Hai mô hình tự train:** cùng `ResidualSmall` backbone, attention **tắt/bật**. Bicubic là mốc so sánh không cần train. Đặt tên cấu hình bật attention là `FaceAttnSR` nếu cần cho báo cáo, nhưng dùng lại head, residual trunk, upsampling và bicubic skip của baseline.
2. **Kết quả trên dữ liệu mặt thật:** PSNR là metric chính; SSIM là metric thứ hai nếu triển khai và kiểm tra được. Có bảng chung trên **cùng test IDs**, số tham số thực đo, vài ảnh so sánh và ví dụ thất bại.
3. **Demo chạy được:** ảnh mặt LR đã crop `64×64` → bicubic, CNN, CNN+attention; ví dụ từ validation set có thể hiển thị thêm HR và PSNR. Chỉ đưa ảnh test vào demo sau khi đã chốt toàn bộ thí nghiệm. Demo phải dùng checkpoint nhóm đã train, không dùng checkpoint tải về rồi gọi là kết quả của nhóm.

Không dùng GAN, diffusion, mask/landmark prior hay face recognition trong MVP. Không đặt mục tiêu chất lượng hay cải thiện PSNR trước khi có số đo thật. Nếu attention không thắng baseline, báo cáo kết quả âm một cách trung thực.

## 2. Tận dụng repo hiện có

Repo đã có dataset/manifest, resize bicubic, `ResidualSmall`, L1, checkpoint, PSNR, test nhanh và smoke script. **Mở rộng code hiện có; không viết lại framework.** Việc cần làm tiếp theo theo đúng thứ tự:

- Nối validation dataset vào CLI train và chọn checkpoint theo PSNR validation. Hiện `train_steps` hỗ trợ `val_loader`, nhưng `main()` chưa truyền nó.
- Thêm attention bật/tắt vào residual block và cấu hình; kiểm tra gradient, shape và đếm tham số.
- Tạo một lệnh evaluation dùng checkpoint đã chọn và một lệnh inference tạo ảnh so sánh.
- Làm demo một file, chỉ sau khi inference bằng CLI đã hoạt động.

Các khóa config cũ cho Track B, LPIPS và profiler có thể để nguyên tạm thời; **đừng triển khai các nhánh đó vì chúng xuất hiện trong config**. Chỉ dọn khi không làm chậm MVP.

## 3. Giao thức dữ liệu tối thiểu

- Dùng ảnh HR CelebAMask-HQ do nhóm tự chuẩn bị theo giấy phép của dataset. Chỉ cần ảnh RGB; không dùng mask. Ảnh LR là **dữ liệu tổng hợp**, lấy từ HR sau khi resize về `256×256` rồi bicubic antialias xuống `64×64` bằng cùng hàm hiện có. Bicubic baseline phóng to **chính LR đó** về `256×256`.
- Dùng một `manifest.csv` cố định với `image_id,relative_hr_path,split`; đường dẫn tương đối so với `images_root`. Nếu có mapping và partition chính thức, dùng `tools/prepare_manifest.py --mapping ... --partition ...`. Nếu không, tạo split train/val/test theo seed cố định, lưu manifest và ghi rõ đây là **image-level split tự tạo**, không phải official hoặc identity-disjoint. Kiểm tra file tồn tại, ID/đường dẫn không trùng giữa các split.
- Chỉ horizontal flip cho train; val/test không augmentation. Không dùng test để chỉnh kiến trúc, số bước, checkpoint hoặc preprocessing.
- Bắt đầu với một tập con nhỏ của **ảnh mặt thật** để xác nhận mô hình học được, sau đó tăng lên theo thời gian/GPU thực tế. Tám ảnh fixture chỉ để kiểm tra pipeline; không đưa metric fixture vào bảng kết quả đồ án.
- Không commit ảnh dataset, ảnh dẫn xuất hoặc ảnh demo chứa dữ liệu bị hạn chế. Checkpoint huấn luyện của nhóm được lưu qua Git LFS theo [danh mục](docs/CHECKPOINTS.md). Xem [LICENSE_AND_DATA.md](LICENSE_AND_DATA.md).

## 4. Các mốc triển khai, theo thứ tự ưu tiên

### Mốc A — Chạy end-to-end trên ảnh mặt thật

**Làm:** giữ smoke hiện có; chuẩn bị manifest thật; sửa CLI train để tạo `train_loader` và `val_loader`, log PSNR validation, lưu `best.pt` theo validation. Cho phép cấu hình số bước/batch để pilot ngắn. Cung cấp lệnh inference CLI tạo ít nhất một ảnh `LR | Bicubic | CNN | HR` từ checkpoint.

**Đạt khi:** `pytest -q` và smoke vẫn chạy; một pilot trên ảnh mặt thật hoàn thành, loss giảm, `best.pt` load lại được, validation chỉ dùng split val, ảnh inference có hình dạng đúng. Nếu model kém bicubic, kiểm tra preprocessing/loss/thời gian train trước khi mở rộng.

### Mốc B — Attention với cùng backbone

**Làm:** thêm một spatial map vào mỗi residual block khi `attention=true`: `Conv2d(C, 1, 3, padding=1) → sigmoid`, nhân map với nhánh residual trước phép cộng skip. Khi `attention=false`, đường tính toán giữ đúng baseline hiện có. Giữ nguyên số kênh, số block, upsampler và loss. Dùng hai config rõ ràng; không tạo `ResidualMatched` hay bộ tìm tham số.

**Đạt khi:** cả hai cấu hình nhận `B×3×64×64` và trả `B×3×256×256`; attention nhận gradient; đếm và ghi **số tham số thật** của từng cấu hình. Chênh lệch tham số nhỏ được công bố, không gọi hai mô hình là khớp tham số tuyệt đối. Chạy một pilot thật cho cả hai để phát hiện lỗi trước full run.

### Mốc C — Demo sớm

**Làm:** dùng một lệnh inference chung cho cả hai checkpoint. Tạo `demo/app.py` một file (ví dụ Gradio) cho ảnh mặt LR đã crop, hiển thị Bicubic/CNN/CNN+attention cạnh nhau. Dùng ví dụ từ validation set để hiện HR trong lúc phát triển; không cho HR đi vào model. Nếu máy trình bày không chạy được UI, chuẩn bị sẵn script xuất grid ảnh từ các checkpoint như phương án dự phòng.

**Đạt khi:** demo chạy lại từ checkpoint thật trên máy nhóm; một người khác có thể làm theo README để mở demo; ảnh đầu vào/đầu ra đúng kích thước. Chú thích rằng SR có thể tạo chi tiết không đúng với khuôn mặt gốc, đặc biệt với ảnh ngoài phân phối train.

### Mốc D — Chạy so sánh và viết báo cáo

**Làm:** chốt manifest, preprocessing, kiến trúc và số bước trước final run. Train baseline và attention với cùng optimizer, batch size, LR, số bước, quy tắc chọn checkpoint và seed. Đánh giá đúng một lần trên test set bằng các checkpoint chọn theo val. Tính PSNR **theo từng ảnh rồi lấy trung bình theo ảnh**; SSIM nếu có thì kiểm tra identical image gần 1 và corrupted image giảm. Lưu CSV per-image, summary, số tham số, thời gian train thực đo và 6–10 ảnh so sánh gồm cả trường hợp attention kém hơn.

**Đạt khi:** có bảng `Bicubic / CNN / CNN+attention` trên cùng test IDs; số ảnh, seed, manifest, checkpoint, config và thời gian train được ghi lại. Nếu chỉ đủ thời gian chạy một seed, ghi rõ hạn chế; nếu đủ GPU, lặp lại 2–3 seed cho hai mô hình. Không gọi so sánh là compute-matched chỉ vì cùng số bước.

## 5. Quy tắc giữ thí nghiệm công bằng mà không xây framework lớn

| Thành phần | Quy tắc MVP |
|---|---|
| Dữ liệu | Cùng manifest và cùng hàm HR→LR cho cả hai mô hình |
| Backbone | Cùng width, depth, upsampler, bicubic skip; chỉ khác attention |
| Train | Cùng batch, optimizer, LR, số bước và seed; đo thời gian thật |
| Chọn checkpoint | PSNR trên validation; không chọn bằng test hoặc ảnh demo |
| Test | Cùng image IDs, cùng cách clamp/crop và công thức PSNR/SSIM |
| Báo cáo | Số tham số thực, ảnh tốt/xấu, hạn chế của synthetic LR và image-level split |

Giữ test tự động gọn: shape/gradient, LR deterministic, split disjoint, checkpoint reload, PSNR sanity. `pytest -q` phải nhanh; smoke 100 bước chạy riêng. Không thêm test chỉ để tăng số lượng test.

## 6. Ngoài phạm vi MVP

**Hoãn:** Track B blur/noise/JPEG, LPIPS, ArcFace, face-mask loss, ESPCN, GAN, automated parameter matching, MAC profiler, latency benchmark phức tạp, paired bootstrap, dashboard, nhiều pipeline train và hạ tầng tracking. Chỉ xem xét một phần mở rộng sau khi **hai model đã train, bảng test đã có và demo đã chạy**.

## 7. Bàn giao và lệnh dự kiến

README phải ghi lệnh thực tế để: cài dependencies, tạo manifest từ đường dẫn người dùng, chạy test/smoke, train mỗi config, evaluate và mở demo. Không ghi lệnh chưa hoạt động như đã được kiểm chứng. Một handoff ngắn sau mỗi mốc gồm: file thay đổi, lệnh đã chạy, dữ liệu thật hay fixture, checkpoint/ảnh kết quả thực có, lỗi còn lại.

Lệnh đã có để kiểm tra nền tảng:

```bash
pytest -q
python tools/smoke_run.py --synthetic --num-images 8 --steps 100 --verify-reload --metric psnr
```

Các lệnh train/evaluate/demo cho MVP chỉ được ghi vào README sau khi code tương ứng được triển khai và chạy thử. Nếu chưa có dataset hoặc GPU, dừng ở code/test có thể xác minh và ghi rõ phần train/demo còn thiếu; không tạo số liệu hoặc checkpoint giả.
