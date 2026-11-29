# Kiến trúc của hệ thống Face-SR

## 1. Luồng dữ liệu chung

Đầu vào chính là tensor RGB `B×3×64×64`; đầu ra là `B×3×256×256`. Tất cả model học phần ánh xạ từ LR sang HR. Bicubic không học tham số và được dùng làm mốc tham chiếu.

```text
HR 256×256 ──degradation──> LR 64×64 ──model──> SR 256×256
       └──────────────────── target ───────────────┘
```

Khi suy luận ảnh LR thật, nhánh HR target không tồn tại. Vì vậy ta chỉ có thể xem ảnh, không thể tính PSNR/SSIM đúng nghĩa.

## 2. Bicubic

Bicubic ước lượng mỗi pixel mới từ lân cận 4×4 bằng hàm nội suy bậc ba. Nó nhanh, ổn định và không cần train, nhưng không học được quy luật của mắt, tóc hoặc đường viền khuôn mặt. Bicubic thường cho ảnh mượt nhưng thiếu chi tiết tần số cao.

Trong dự án, Bicubic có hai vai trò:

1. tạo LR sạch (Track A) khi thu nhỏ HR;
2. làm baseline khi phóng LR trở lại kích thước HR.

## 3. ResidualSmall

`ResidualSmall` là CNN nhỏ gồm lớp trích xuất đặc trưng, chuỗi residual block và bộ phóng đại PixelShuffle ×4. Mỗi residual block học một phần hiệu chỉnh rồi cộng với đầu vào của block:

\[
\mathbf{y}=\mathbf{x}+F(\mathbf{x}).
\]

Đường tắt giúp gradient truyền ổn định và cho phép mạng tập trung vào phần chi tiết còn thiếu. PixelShuffle biến kênh đặc trưng thành độ phân giải không gian, tránh phải nội suy đầu ra nhiều lần.

Mô hình có khoảng 0,44 triệu tham số nên dễ train và chạy nhanh, nhưng receptive field và năng lực biểu diễn hạn chế.

## 4. FaceAttnSR

`FaceAttnSR` giữ nguyên backbone của `ResidualSmall` và thêm nhánh spatial attention trong từng residual block. Từ nhánh phần dư `R(F)` gồm 48 kênh, một convolution `3×3` (`48 → 1`) qua hàm sigmoid tạo bản đồ spatial attention một kênh `A(F)` trong khoảng `(0,1)`. Bản đồ này được broadcast cho cả 48 kênh để điều chế phần dư trước phép cộng tắt:

\[
\mathbf{A}(\mathbf{F}) = \sigma\!\left(\operatorname{Conv}_{3\times 3}^{48\to 1}(R(\mathbf{F}))\right), \qquad
\mathbf{F}_{\text{out}} = \mathbf{F} + R(\mathbf{F}) \odot \mathbf{A}(\mathbf{F}).
\]

Ý tưởng là tăng trọng số tại vùng hữu ích như mắt, miệng và đường biên. Tuy nhiên attention không tự tạo thêm thông tin đã mất; nếu backbone nhỏ hoặc mask chưa học được ngữ nghĩa mặt, lợi ích có thể rất ít. Kết quả test của dự án cho thấy FaceAttnSR không vượt ResidualSmall, đây là một kết quả âm cần được báo cáo trung thực.

## 5. SwinIR 30k

`FaceSwinIR` trong code là cấu hình SwinIR-M ×4 được huấn luyện trên ảnh mặt, không phải một kiến trúc công bố mới. Mô hình gồm:

1. convolution đầu vào để tạo shallow features;
2. nhiều Residual Swin Transformer Block (RSTB);
3. convolution hợp nhất đặc trưng sâu;
4. PixelShuffle ×4;
5. global bicubic skip để model học phần dư so với nội suy.

### Window self-attention

Thay vì attention toàn ảnh có chi phí bậc hai theo số pixel, Swin Transformer chia feature map thành cửa sổ 8×8 và chỉ tính attention trong từng cửa sổ. Các block kế tiếp dịch cửa sổ (`shifted window`) để thông tin truyền qua biên cửa sổ.

Với truy vấn `Q`, khóa `K` và giá trị `V`, attention có dạng:

\[
\operatorname{Attention}(Q,K,V)=\operatorname{Softmax}\left(\frac{QK^T}{\sqrt{d}}+B\right)V,
\]

trong đó `B` là relative position bias. Cơ chế này giúp mô hình liên kết các vùng xa hơn CNN nhỏ nhưng vẫn giữ chi phí khả thi.

SwinIR dùng trong dự án có khoảng 11,9 triệu tham số, lớn hơn hai CNN khoảng 27 lần. Vì vậy mức tăng chất lượng phản ánh đồng thời kiến trúc transformer, dung lượng mô hình và compute; không nên quy toàn bộ chênh lệch cho attention.

## 6. EMA là gì?

EMA (Exponential Moving Average) không phải model thứ năm. Sau mỗi optimizer step, một bản sao trọng số được cập nhật:

\[
\theta_{EMA}\leftarrow\beta\theta_{EMA}+(1-\beta)\theta.
\]

Bản EMA làm mượt dao động giữa các bước train và thường ổn định hơn khi validation. Hạ tầng EMA được bổ sung khi phát triển SwinIR, nên checkpoint ResidualSmall/FaceAttnSR cũ chỉ có raw weights. Trong tài liệu công khai, “SwinIR 30k (EMA)” nghĩa là cùng kiến trúc SwinIR nhưng suy luận bằng `ema_state_dict` ở step 30.000.

## 7. Fine-tune 5k

Fine-tune 5k bắt đầu một run mới từ EMA của SwinIR 30k, nhưng optimizer và scheduler được khởi tạo lại. Nó học với hỗn hợp LR Track A và LR tổng hợp có blur, noise, JPEG. Mục tiêu là tăng robustness, không phải tạo một kiến trúc mới.

Kết quả cho thấy trade-off rõ ràng: tốt hơn trên suy giảm mô phỏng nhưng giảm nhẹ trên bicubic sạch. Khi dùng thực tế, chọn checkpoint theo domain đầu vào thay vì mặc định cho rằng checkpoint mới hơn luôn tốt hơn.


## 8. FaceResUNet (thử nghiệm)

`FaceResUNet` (`src/face_sr/models/res_unet.py`, config `configs/face_res_unet.yaml`) là U-Net phần dư theo kiểu **pre-upsampling**: ảnh LR được phóng bicubic ×4 trước, sau đó mạng làm việc trực tiếp trên ảnh 256×256.

```text
LR 64×64 ──bicubic×4──> I_bic 256×256 ──head──> Encoder ──> Bottleneck 32×32 ──> Decoder ──tail──> R
                                                     └──── skip (concat) ────┘
SR = R + I_bic
```

- **Encoder:** mỗi tầng gồm `num_blocks` ResidualBlock, sau đó Conv stride 2. Cấu hình mặc định `channel_mults=[1,2,4,4]` cho các mức 256 → 128 → 64 → 32.
- **Decoder:** Conv + PixelShuffle(2), nối với skip của encoder rồi qua Conv1×1 và ResidualBlock. Có thể đổi sang `bilinear` / `transpose` và `skip_mode: add`.
- **Không dùng BatchNorm.** Mặc định không có norm; tùy chọn `norm: groupnorm`.
- **Global bicubic skip:** mạng chỉ học phần dư $R$; đầu ra không clamp khi train. Với `zero_init_tail: true`, ở step 0 đầu ra đúng bằng bicubic.

Cấu hình mặc định có 3.384.707 tham số, nằm giữa hai CNN (≈0,44M) và SwinIR (≈11,9M). Vì mọi tích chập ở tầng đầu chạy ở 256×256, FLOPs và bộ nhớ activation cao hơn nhiều so với ResidualSmall dù số tham số chưa tới một phần ba SwinIR. Config train dùng cùng protocol Track A / 30k step / batch 16 với baseline, nhưng có thêm warmup-cosine và EMA như SwinIR; cần ghi rõ khác biệt này khi so sánh. Chưa có kết quả test cho mô hình này.
