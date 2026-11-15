# Rà soát kiến trúc chuyên ảnh mặt

## Mục tiêu và tiêu chí

Người dùng muốn các **kiến trúc chính đều được thiết kế riêng cho ảnh mặt**. Train một mô hình SR tổng quát trên ảnh mặt không làm kiến trúc đó trở thành chuyên ảnh mặt; vì vậy RRDBNet, RRDB-GAN và SwinIR-M không còn là ứng viên chính. Bicubic vẫn có thể là mốc không học.

Giao thức đang xét là một crop mặt đã căn chỉnh: cùng ảnh LR 128×128 và HR 512×512 cho mọi phương pháp. Với mô hình phục hồi nhận đầu vào 512×512, chỉ được phóng **chính ảnh LR 128 đó** lên 512 bằng bicubic trước khi đưa vào mạng. Không được dùng ảnh suy giảm 512 chứa thêm thông tin so với LR chung. Giao thức này là **biến thể của project**, không được mô tả là tái hiện nguyên thí nghiệm trong paper.

## Ứng viên

| Kiến trúc | Thành phần chuyên ảnh mặt và giao thức gốc | Điều kiện khi dùng trong project |
| --- | --- | --- |
| [SPARNet](https://github.com/chaofengc/Face-SPARNet) | Face Attention Units; cấu hình tác giả công bố 16→128 (×8). | Muốn dùng 128→512 (×4) phải sửa thang phóng và kiểm tra lại kiến trúc, bộ nhớ, kết quả. Gọi rõ là **SPARNet-x4 biến thể**. |
| [SPARNetHD](https://github.com/chaofengc/Face-SPARNet) | Mở rộng SPARNet để xuất ảnh mặt căn chỉnh 512×512, có discriminator đa tỉ lệ. | Phù hợp về kích thước đầu ra; repo ghi cần ít nhất **25 GB VRAM** với batch 2. Cần profile GPU trước khi hứa train. |
| [HiFaceGAN](https://github.com/Lotayou/Face-Renovation) | Các khối Collaborative Suppression and Replenishment cho phục hồi mặt trên khung 512×512. | Phải đưa cùng LR 128 lên khung 512 và ghi đây là biến thể ×4 của project. Repo tác giả ghi cấu hình mặc định phù hợp P100 16 GB, nhưng vẫn phải profile cấu hình thực tế. |
| [PSFRGAN](https://github.com/chaofengc/PSFRGAN) | Phục hồi mặt bằng prior ngữ nghĩa từ mạng face parsing và GAN. | Có mã train và cần parsing masks/FPN; phải bảo đảm FPN và mọi prior không học từ split test. Repo ghi batch 1 cần ít nhất 8 GB VRAM. |
| [GFPGAN](https://github.com/TencentARC/GFPGAN) | Generative facial prior và các discriminator cho thành phần mắt, miệng. | Recipe chính thức dùng StyleGAN2 pretrained trên FFHQ, landmarks và ArcFace; nếu giữ prior ấy thì không còn là phép so sánh “chỉ train CelebA-HQ”. Recipe công bố dùng 4 GPU. |
| [CodeFormer](https://github.com/sczhou/CodeFormer/blob/master/docs/train.md) | Codebook khuôn mặt và Transformer để phục hồi mặt. | Quy trình train nhiều giai đoạn, bắt đầu từ VQGAN; nếu dùng prior pretrained FFHQ phải báo rõ nguồn dữ liệu ngoài. |

## Trạng thái sau profile

**SPARNet-x4-L1 và HiFaceGAN-x4-L1** đã được ghép vào cùng loader và evaluator, kiểm tra forward/backward trên T4 bằng tensor ngẫu nhiên. SPARNet-x4 là biến thể 128→512 của kiến trúc gốc, còn HiFaceGAN-x4 nhận LR128 sau phóng bicubic. Cả hai mới có nhánh L1 tái tạo; chưa có checkpoint train GPU trên ảnh thật hay kết quả so sánh. **PSFRGAN** vẫn cần FPN/mask train-only. **SPARNetHD** là ứng viên khi profile xác nhận VRAM đủ cho recipe GAN. GFPGAN và CodeFormer phù hợp làm tham khảo hoặc mở rộng khi nhóm chấp nhận prior pretrained trên FFHQ và chi phí train nhiều giai đoạn.

Chưa chốt cấu hình train dài trước khi đo throughput trên ảnh thật và đường validation. Nếu chỉ dùng CelebA-HQ, báo cáo phải mô tả rõ đây là huấn luyện lại trên dữ liệu của project, không phải tái hiện điểm số paper gốc.
