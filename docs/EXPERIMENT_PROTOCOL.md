# Giao thức thực nghiệm v1 — Face SR 128→512

## Câu hỏi

Trên cùng ảnh mặt LR 128×128, các kiến trúc chú ý không gian (SPARNet), phục hồi bằng GAN (HiFaceGAN) và prior phân vùng mặt (PSFRGAN) đổi chất lượng ảnh 512×512 ra sao? Với thời gian GPU và dữ liệu khác nhau, báo cáo phải tách quan sát thực nghiệm khỏi suy luận về kiến trúc.

## Dữ liệu

- Nguồn hiện có: CelebAMask-HQ gồm 30.000 ảnh 1024×1024. Giữ split sẵn có: 24.183 train, 2.993 val, 2.824 test; **không khẳng định identity-disjoint**.
- Tạo HR RGB 512×512 từ ảnh nguồn bằng Pillow bicubic; tạo LR RGB 128×128 từ HR bằng Pillow bicubic. Bộ 30.000 cặp PNG đã được lưu ở máy cục bộ để kiểm tra recipe. Train trên Modal và notebook Kaggle sinh cặp LR/HR trực tiếp từ JPEG trong RAM để tiết kiệm lưu trữ; benchmark 256 validation vẫn lưu PNG và SHA-256 từng cặp trong `pairs.csv`.
- `benchmarks/celebahq_val_256.json` khóa 256 ID validation; test không dùng để chọn cấu hình hoặc checkpoint.
- Mọi mô hình nhận cùng thông tin LR128. Mô hình cần khung 512 chỉ được nhận LR128 phóng bicubic lên 512.
- Giao thức hiện tại chỉ có **bicubic x4 sạch**. Blur/noise/JPEG và ảnh thật là track riêng, chỉ thêm sau khi khóa recipe và train/eval hoạt động.
- Không dùng mask hoặc mạng face parsing học từ val/test. Với PSFRGAN, FPN phải học từ train split hoặc khai báo rõ nguồn pretrained ngoài tập.

## Mô hình và mức hoàn thành

1. Bicubic: mốc không học, đã chạy đủ 256 ảnh validation.
2. SPARNet-x4-L1: lấy generator chính thức ở commit `b1a09862b7b8048c5a2544c9efd52461796ec895`, đổi `in_size=128`, `out_size=512`, train với L1. Pilot 200 bước trên ảnh thật Modal T4 đã chạy xong; `max_ch=128`, `res_depth=10`, VRAM đỉnh 8,84 GiB. Đây là **biến thể project**, không phải SPARNet gốc ×8 hoặc SPARNetHD GAN.
3. HiFaceGAN-x4-L1: adapter lấy đúng generator tác giả ở commit `d7996608de9da325039ad71d6c73962941715d22`, phóng LR128 lên 512 bằng PyTorch bicubic trước khi vào mạng. Pilot 200 bước trên ảnh thật Modal T4 đã chạy xong với `ngf=48`, VRAM đỉnh 13,62 GiB; chưa có discriminator/loss GAN. Đây là **biến thể kiến trúc L1**, không phải kết quả HiFaceGAN paper.
4. PSFRGAN: cần tạo mask từ annotation train, train FPN trên train split, rồi adapter GAN; không dùng pretrained FPN từ FFHQ nếu bảng chính tuyên bố CelebA-only.
5. SPARNetHD: chỉ là ứng viên khi GPU đủ VRAM; repo tác giả báo ít nhất 25 GB với batch 2.

## Các gate trước khi báo cáo điểm học được

- Forward, backward, checkpoint reload trên một batch; ghi GPU, VRAM đỉnh và giây/bước.
- Pilot ngắn để phát hiện NaN, hỏng ảnh, lỗi resume và OOM. Pilot 200 bước **không chứng minh hội tụ**.
- Train dài theo ngân sách sau khi có ước tính giây/bước. Ghi số bước, số ảnh đã xem, loss, seed, commit, cấu hình, checkpoint và GPU giờ.
- Chọn checkpoint bằng validation. Sau khi chốt mới chạy test một lần.

## Chỉ số

PSNR RGB và SSIM RGB trên tensor float [0,1], crop 4 px mỗi mép, trung bình theo ảnh. SSIM dùng cửa sổ Gaussian 11×11, sigma 1,5 và dynamic range 1. Ghi thêm ví dụ định tính theo cùng ID. Có thể bổ sung LPIPS khi cố định thư viện và weights; không trộn kết quả từ quy ước khác.

`tools.compare_results` chỉ chấp nhận các CSV có cùng tập ID và tính chênh lệch theo từng cặp ảnh với khoảng tin cậy bootstrap 95% (2.000 lần, seed 42). Khoảng này biểu diễn bất định theo mẫu validation, không sửa được sai lệch do pilot quá ngắn hoặc khác recipe loss.

Baseline bicubic trên 256 validation: PSNR 31,0648 dB; SSIM 0,84735. Kết quả 5.000 bước trên đúng bộ này: SPARNet 27,4366 dB / 0,75116; HiFaceGAN 19,4549 dB / 0,74123. So với mốc 200, SPARNet tăng 5,42 dB và HiFaceGAN tăng 0,037 SSIM nhưng gần như đứng yên về PSNR. Hai mô hình mới thấy khoảng 21% tập train; lượt 25.000 bước (~1,03 epoch) được dùng làm gate tiếp theo trước khi quyết định kéo dài L1 hay chuyển sang loss cảm nhận/GAN. Kết quả mô hình phải được so với baseline trên **cùng** benchmark, không so trực tiếp với số paper gốc do khác dữ liệu và recipe.

## Ngân sách

Ưu tiên Kaggle T4 miễn phí khi có input dữ liệu hợp lệ. T4×2 có VRAM riêng. Pilot ảnh thật trên Modal T4, batch 1, PyTorch 2.6 AMP: SPARNet 128/10 có 12,02M tham số, 8,84 GiB VRAM đỉnh và khoảng 0,2 giây/bước sau khi khởi động; HiFaceGAN `ngf=48` có 79,87M tham số, **13,62 GiB** VRAM đỉnh và khoảng 0,35 giây/bước. Phép profile HiFaceGAN bằng tensor ngẫu nhiên trước đó chỉ báo 3,39 GiB và không đại diện cho train ảnh thật có optimizer; dùng số đo pilot thực để chọn GPU. [Bảng giá Modal](https://modal.com/pricing) cho T4 và chi phí CPU/RAM cần được kiểm tra theo thời điểm chạy; ngân sách project do người dùng nêu là khoảng $27.
