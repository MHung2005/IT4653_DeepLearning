# Khám phá và Phân tích Dữ liệu (Exploratory Data Analysis - EDA) — Face-SR ×4

Thư mục này chứa bộ công cụ **Jupyter Notebooks** phân tích và khám phá dữ liệu toàn diện cho dự án Face Super-Resolution ×4 (`IT4653_DeepLearning`). Các notebook được thiết kế nhằm mục đích nghiên cứu, trực quan hóa và kiểm chứng các giả thuyết khoa học về dữ liệu khuôn mặt trước và sau quá trình suy giảm (degradation).

---

## 1. Cấu trúc và Mục tiêu của các Notebook

| Notebook | Tên chuyên đề | Mục tiêu chính |
| :--- | :--- | :--- |
| **`01_dataset_overview_and_splits.ipynb`** | Tổng quan tập dữ liệu & Phân chia tập | Kiểm tra tính toàn vẹn (checksum SHA-256), tỷ lệ phân chia Train/Val/Test (24.183 / 2.993 / 2.824), tính độc lập danh tính (identity separation) và trực quan hóa phân bố ảnh ngẫu nhiên. |
| **`02_pixel_and_color_distribution.ipynb`** | Phân phối không gian màu & Giá trị điểm ảnh | Thống kê mô tả (mean, std, min, max) trên 3 kênh RGB, phân tích độ sáng (Luminance) và độ tương phản (Contrast), phát hiện ảnh bất thường (underexposed/overexposed) và kiểm tra chuẩn hóa tensor trong $[0.0, 1.0]$. |
| **`03_spatial_frequency_and_degradation.ipynb`** | Miền tần số (FFT) & Giải mã quá trình suy giảm | Biểu diễn phổ biên độ 2D FFT và mật độ phổ năng lượng xuyên tâm (Radial PSD), chứng minh sự mất mát tần số cao; giải mã chi tiết chuỗi suy giảm SPARNetHD-style (Blur, Downsampling, Noise, JPEG) và so sánh các preset Mild / Medium / Severe. |
| **`04_image_quality_and_sharpness.ipynb`** | Độ sắc nét & Cấu trúc biên cạnh | Đo lường độ nét tự nhiên bằng phương sai toán tử Laplacian ($\sigma^2_{\text{Laplacian}}$), trích xuất bản đồ gradient và biên cạnh (Sobel, Canny), định lượng năng lượng biên bị mất ở các vùng ngữ nghĩa (mắt, mũi, miệng) làm cơ sở cho hàm loss và kiến trúc mô hình. |
| **`05_real_world_lr_domain_gap.ipynb`** | Khoảng cách phân phối thực tế (Domain Gap) | Khảo sát dữ liệu ảnh thực WIDER FACE (kích thước khuôn mặt gốc từ ~15px đến ~60px), phân tích sự sai lệch phân phối (Domain Gap) giữa LR tổng hợp và LR thực tế; luận giải nguyên nhân không tính PSNR/SSIM trên ảnh thực và rủi ro sinh chi tiết ảo (Hallucination). |

---

## 2. Hướng dẫn Cài đặt & Chạy

### A. Kích hoạt môi trường và cài đặt phụ thuộc
Các notebook sử dụng thêm các thư viện vẽ đồ thị khoa học `matplotlib` và `seaborn`:

```bash
# Kích hoạt môi trường Python của dự án (Python >= 3.10)
# Trên Linux/macOS:
source .venv/bin/activate
# Trên Windows:
.venv\Scripts\activate

# Cài đặt các gói phụ thuộc mở rộng cho EDA
pip install matplotlib seaborn ipykernel jupyter
```

### B. Mở và thực thi Notebook
Bạn có thể mở các notebook trực tiếp bằng:
- **Visual Studio Code / Cursor**: Cài extension *Jupyter* và mở từng file `.ipynb`, chọn Python kernel tương ứng.
- **Jupyter Lab / Notebook**:
  ```bash
  jupyter lab eda/
  ```

---

## 3. Cơ chế Tự phát hiện Dữ liệu & Fallback thông minh (Smart Data Detection)

Tất cả các notebook trong thư mục này đều được xây dựng cơ chế **Dual Mode** tự động phát hiện dữ liệu:

1. **Chế độ dữ liệu đầy đủ (Full Dataset Mode):**
   - Tự động quét tìm thư mục ảnh CelebAMask-HQ theo các vị trí:
     - `data/CelebAMask-HQ/CelebA-HQ-img/`
     - `data/CelebA-HQ-img/`
     - Cấu hình trong `configs/base.yaml`.
   - Đọc danh sách phân chia chuẩn từ `data/splits/manifest.csv`.
2. **Chế độ ngoại tuyến / Ảnh mẫu (Offline / Fallback Mode):**
   - Nếu máy tính của người dùng chưa tải tập dữ liệu 30.000 ảnh (~1.3 GB), notebook sẽ **tự động chuyển sang chế độ dự phòng**:
     - Sử dụng ảnh mẫu CC0 chất lượng cao có sẵn: `demo/examples/bodor_hr256.png` và `demo/examples/bodor_lr64_track_a.png`.
     - Sử dụng bộ sinh dữ liệu tổng hợp `FaceSRDataset(synthetic=True)` tích hợp sẵn trong package `face_sr`.
   - **Đảm bảo 100% không bao giờ gặp lỗi `FileNotFoundError`**, giúp người đánh giá và cộng đồng có thể chạy kiểm thử mã nguồn ngay lập tức.

---

## 4. Nguyên tắc Khoa học & Trung thực số liệu (Honest Reporting)

- **Bảo vệ tập Test:** Tập Test (2.824 ảnh) chỉ được quan sát thống kê hình học/phân bố trong notebook 01, không bị rò rỉ dữ liệu (data leakage) vào các quá trình phân tích đặc trưng dùng để thiết kế hàm mất mát.
- **Tính toán chuẩn xác:** Mọi phép tính màu sắc, độ sáng, gradient đều được chuẩn hóa về dải $[0.0, 1.0]$.
- **Không ngụy tạo chỉ số:** Khẳng định rõ nguyên tắc không tính toán PSNR/SSIM giả mạo cho các ảnh chụp thực tế không có ảnh HR đối chứng đồng bộ.
