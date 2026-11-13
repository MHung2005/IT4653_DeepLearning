# Giao thức thực nghiệm v0.2 — phương pháp đã chốt

## Câu hỏi nghiên cứu

1. Trên cùng ảnh mặt LR 128×128, RRDBNet và SwinIR-M ×4 train trên ảnh mặt cải thiện ảnh HR 512×512 so với Bicubic thế nào?
2. Khi dùng cùng generator RRDBNet, huấn luyện thêm perceptual/GAN loss thay đổi độ sắc nét và độ trung thành với HR ra sao?
3. HiFaceGAN chuyên ảnh mặt có lợi thế gì trước các phương pháp ×4 còn lại trên LR suy giảm hỗn hợp và ảnh LR chụp thật?

## Giao thức chung

- Input thông tin: crop mặt RGB 128×128; target: RGB 512×512. Ảnh HR được crop/căn chỉnh nhất quán trước khi tạo LR. Bài toán chính không bao gồm phát hiện hoặc căn chỉnh khuôn mặt.
- RRDBNet, SwinIR-M ×4 và RRDB-GAN nhận tensor LR 128×128, xuất HR 512×512. HiFaceGAN nhận **cùng LR đó** sau khi phóng bicubic lên khung 512×512; không được thay bằng một ảnh LQ 512 có nhiều thông tin hơn. Ghi rõ đây là cách áp dụng HiFaceGAN cho giao thức ×4 của project.
- Mọi phương pháp train trên cùng tập HR và cùng phân phối tạo LR. LR train được tạo ngẫu nhiên với seed có ghi log; LR validation/test được tạo cố định và lưu checksum. Track A là bicubic antialias 512→128. Track B gồm blur, noise và JPEG với các mức mild/medium/severe đã đóng băng trước khi xem kết quả. Bộ benchmark 256 ID hiện chỉ khóa **ID**; cần tạo lại cặp LR/HR ở kích thước mới và kiểm tra checksum trước khi train.
- CelebAMask-HQ: bảo toàn split chính thức hiện có (`train`, `val`, `test`) và ghi checksum manifest. Test không tham gia chọn checkpoint hoặc điều chỉnh hyperparameter. Không gọi split hiện có là identity-disjoint nếu chưa kiểm chứng.
- FFHQ: nếu tải đầy đủ 70.000 ảnh theo ID gốc, dành `00000–59999` cho train, `60000–64999` cho validation, `65000–69999` cho test. Không dùng FFHQ test để chọn mô hình. Kiểm tra ảnh trùng giữa các nguồn trước khi khóa tập. Nếu nguồn FFHQ thiếu ID hoặc có phiên bản khác, dừng và cập nhật manifest minh bạch. Pilot kỹ thuật có thể bắt đầu từ CelebA-HQ hiện có; kết quả pilot CelebA-only không được trình bày như kết quả train kết hợp.
- Helen: chỉ thêm khi xác minh được ảnh HR, quyền sử dụng và giao thức crop. Đánh giá trên LR tổng hợp từ HR; không gọi đây là tập LR–HR camera thật.
- Bộ LR chụp thật: ảnh/crop và nguồn gốc cố định, không có HR thì chỉ có bảng ảnh và nhận xét; không tính PSNR/SSIM giả.

## Các lượt chạy

1. Audit dữ liệu, tạo manifest hợp nhất và benchmark cố định; kiểm thử không rò rỉ split.
2. Hiện thực RRDBNet-x4, SwinIR-M-x4, RRDB-GAN-x4 và HiFaceGAN-512; kiểm tra shape, gradient, strict checkpoint reload và một batch train trên GPU. SwinIR-M là kiến trúc tổng quát train trên dữ liệu mặt, không phải kiến trúc face-specific mới. Class `FaceSwinIR` ở project cũ có ít nhất hai thay đổi so với SwinIR gốc (bỏ RGB mean cố định, thêm bicubic skip toàn cục); nếu tái sử dụng các thay đổi này phải ghi thành biến thể riêng. Đếm riêng tham số generator và discriminator từ đúng cấu hình chạy. Tham số SwinIR-M/RRDB tham khảo lần lượt khoảng 11,9M/16,7M; con số 70–90M của HiFaceGAN trong tài liệu tác giả không thay thế số đếm thực tế.
3. Profile 100 bước từng mô hình trên GPU phù hợp sau khi kiểm tra VRAM; không mặc định L4/A10G đủ cho ảnh HR 512. Ghi throughput, VRAM, chi phí ước tính từ thời gian đo được. HiFaceGAN chỉ chuyển sang train dài nếu pilot ổn định và nằm trong ngân sách.
4. Pilot 2.000–5.000 bước mỗi mô hình. Chỉ chạy dài hơn sau khi pipeline, loss, ảnh và checkpoint đều hợp lệ; không coi 5.000 bước là mức huấn luyện đủ để kết luận mô hình nào tốt nhất.
5. Train chính theo ngân sách và đường validation đã đo. RRDB-GAN khởi tạo từ RRDBNet để so sánh trên cùng generator; ghi riêng số bước tái tạo, số bước đối kháng, số ảnh đã xem và GPU giờ. Không diễn giải bảng chất lượng như phép cô lập tác dụng kiến trúc khi loss hoặc compute khác nhau.

## Đánh giá và báo cáo

- Cùng ảnh và cùng crop cho tất cả: PSNR RGB, SSIM RGB, `crop_border=4`, LPIPS; ghi rõ phiên bản thư viện và quy ước tính. Báo PSNR/SSIM cùng nhận xét hình ảnh vì GAN có thể tạo texture đẹp nhưng sai chi tiết mặt.
- Bảng riêng cho từng tập nguồn và từng kiểu LR; báo khoảng tin cậy theo cặp ảnh khi so sánh mô hình trên cùng benchmark.
- Báo tham số generator (mô hình dùng khi suy luận), discriminator (nếu có), thời gian/GPU giờ, VRAM và thời gian suy luận. Không trộn tham số generator với tổng tham số lúc train; không quy chênh lệch chất lượng chỉ cho kiến trúc khi loss, tham số hoặc compute khác nhau.
- Lưu ảnh demo có tên phương pháp. Với real LR không có HR, ghi rõ đánh giá chỉ mang tính trực quan và chi tiết sinh ra có thể không đúng người thật.

## Giới hạn đã biết

HiFaceGAN gốc là bài toán phục hồi ảnh LQ trên khung 512×512, không nhận trực tiếp tensor LR 128×128 như ba mô hình ×4. So sánh trong project chỉ hợp lệ khi mọi phương pháp xuất phát từ cùng thông tin LR 128 và cùng HR 512. Bốn phương pháp có số tham số, loss và chi phí train khác nhau; RRDBNet/RRDB-GAN là cặp đối chứng về cách train, không phải hai generator khác kiến trúc. FFHQ chưa hiện diện trên máy; chưa có bộ cặp LR–HR khuôn mặt chụp thật được xác minh.
