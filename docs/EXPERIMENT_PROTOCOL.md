# Giao thức thực nghiệm v0.1

## Câu hỏi nghiên cứu

1. Khi dùng cùng dữ liệu ảnh mặt, spatial attention (SPARNet-x4) và shifted-window attention (FaceSwinIR-x4) cải thiện khôi phục ảnh so với Bicubic thế nào?
2. Hai generator GAN (residual và RRDB) đổi chất lượng cảm nhận và độ trung thành với HR ra sao?
3. Kết quả có giữ được trên ảnh mặt từ nguồn khác và LR chụp thật không?

## Giao thức chung

- Input: crop mặt RGB 64×64; target: RGB 256×256. Không tự phát hiện/căn chỉnh mặt trong bài toán chính.
- Mọi phương pháp train trên cùng tập HR và cùng phân phối tạo LR. LR train được tạo ngẫu nhiên với seed có ghi log; LR validation/test được tạo cố định và lưu checksum. Track A là bicubic antialias. Track B gồm blur, noise và JPEG với các mức mild/medium/severe đã đóng băng trước khi xem kết quả.
- CelebAMask-HQ: bảo toàn split chính thức hiện có (`train`, `val`, `test`) và ghi checksum manifest. Test không tham gia chọn checkpoint hoặc điều chỉnh hyperparameter. Không gọi split hiện có là identity-disjoint nếu chưa kiểm chứng.
- FFHQ: nếu tải đầy đủ 70.000 ảnh theo ID gốc, dành `00000–59999` cho train, `60000–64999` cho validation, `65000–69999` cho test. Không dùng FFHQ test để chọn mô hình. Kiểm tra ảnh trùng giữa các nguồn trước khi khóa tập. Nếu nguồn FFHQ thiếu ID hoặc có phiên bản khác, dừng và cập nhật manifest minh bạch.
- Helen: chỉ thêm khi xác minh được ảnh HR, quyền sử dụng và giao thức crop. Đánh giá trên LR tổng hợp từ HR; không gọi đây là tập LR–HR camera thật.
- Bộ LR chụp thật: ảnh/crop và nguồn gốc cố định, không có HR thì chỉ có bảng ảnh và nhận xét; không tính PSNR/SSIM giả.

## Các lượt chạy

1. Audit dữ liệu, tạo manifest hợp nhất và benchmark cố định; kiểm thử không rò rỉ split.
2. Hiện thực bốn mô hình; kiểm tra shape, gradient, strict checkpoint reload và một batch train trên GPU.
3. Profile 100 bước từng mô hình trên GPU rẻ phù hợp (L4/A10G nếu đủ VRAM). Ghi throughput, VRAM, chi phí ước tính từ thời gian đo được.
4. Pilot 2.000–5.000 bước mỗi mô hình. Chỉ chạy full sau khi pipeline, loss, ảnh và checkpoint đều hợp lệ.
5. Train chính với cùng số mẫu đã xem ở giai đoạn tái tạo. Với GAN, ghi riêng số bước khởi tạo generator và số bước đối kháng; không diễn giải như cùng chi phí với mô hình không GAN.

## Đánh giá và báo cáo

- Cùng ảnh và cùng crop cho tất cả: PSNR RGB, SSIM RGB, `crop_border=4`, LPIPS; ghi rõ phiên bản thư viện và quy ước tính. Báo PSNR/SSIM cùng nhận xét hình ảnh vì GAN có thể tạo texture đẹp nhưng sai chi tiết mặt.
- Bảng riêng cho từng tập nguồn và từng kiểu LR; báo khoảng tin cậy theo cặp ảnh khi so sánh mô hình trên cùng benchmark.
- Báo tham số generator, discriminator (nếu có), thời gian/GPU giờ, VRAM và thời gian suy luận. Không quy chênh lệch chất lượng chỉ cho kiến trúc khi loss, tham số hoặc compute khác nhau.
- Lưu ảnh demo có tên phương pháp. Với real LR không có HR, ghi rõ đánh giá chỉ mang tính trực quan và chi tiết sinh ra có thể không đúng người thật.

## Giới hạn đã biết

Các paper face restoration 512×512 như SPARNetHD, HiFaceGAN, GFPGAN không cùng bài toán 64→256. Để đưa chúng vào bảng chính phải đổi giao thức và train lại toàn bộ baseline. FFHQ chưa hiện diện trên máy; chưa có bộ cặp LR–HR khuôn mặt chụp thật được xác minh.
