# Kế hoạch Xây dựng Thư mục EDA (Jupyter Notebooks) cho Dự án Face-SR

## Goal Description
Dự án Face-SR hiện tại đã hoàn thiện xuất sắc về kiến trúc mô hình (ResidualSmall, FaceAttnSR, SwinIR), quy trình huấn luyện, EMA, benchmark và đóng gói demo. Tuy nhiên, dự án vẫn thiếu một khâu quan trọng trong vòng đời phát triển học sâu: **Khám phá và Phân tích Dữ liệu (Exploratory Data Analysis - EDA)**.

Mục tiêu của kế hoạch này là thiết kế cấu trúc một thư mục chuyên biệt `eda/` chứa các **Jupyter Notebooks** độc lập, trực quan và có tính tương tác cao. Các notebook này sẽ phân tích toàn diện dữ liệu khuôn mặt: từ thống kê phân chia tập (splits), phân phối không gian màu và độ sáng, phân tích phổ tần số bị mất mát do suy giảm (degradation), đo lường độ sắc nét (sharpness), cho đến khoảng cách phân phối (domain gap) giữa ảnh tổng hợp và ảnh chụp thực tế.

> [!NOTE]
> Theo đúng yêu cầu của người dùng:
> - **CHƯA CẦN CODE** trong lượt này.
> - **Chưa cần lưu vào thư mục `reports/`** để chèn vào báo cáo LaTeX.

---

## User Review Required

> [!IMPORTANT]
> **Khả năng chạy offline / fallback khi không có tập CelebAMask-HQ 30k ảnh trên máy cục bộ:**
> Vì bộ dữ liệu đầy đủ (30.000 ảnh ~1.3 GB) không được lưu trong Git theo chính sách của nhóm, các notebook cần được thiết kế với cơ chế tự phát hiện dữ liệu:
> 1. Nếu có `data/CelebA-HQ-img/` hoặc cấu hình trong `configs/base.yaml`: Chạy phân tích trên dữ liệu thực.
> 2. Nếu không có dữ liệu đầy đủ: Tự động dùng ảnh mẫu trong `demo/examples/` (ảnh CC0 `bodor_hr256.png`) và bộ sinh dữ liệu `FaceSRDataset(synthetic=True)` có sẵn trong dự án để toàn bộ notebook vẫn chạy mượt mà, không gặp lỗi `FileNotFoundError`.

> [!WARNING]
> **Thư viện phụ thuộc cho EDA:**
> Để vẽ biểu đồ trực quan trong Jupyter Notebooks, môi trường cần thêm `matplotlib` và `seaborn` (hiện tại `pyproject.toml` đã có `torch`, `torchvision`, `pillow`, `numpy`, `pandas`, `gradio`). Cần xác nhận cài đặt thêm `matplotlib`, `seaborn` và `ipykernel`/`jupyter`.

---

## Open Questions

1. **Phân phối thuộc tính khuôn mặt (Attributes)**: Bạn có đang lưu trữ file nhãn 40 thuộc tính gốc của CelebA (`list_attr_celeba.txt`) trên máy không? Nếu có, notebook có thể phân tích tương quan thuộc tính (nam/nữ, tuổi, đeo kính, râu...); nếu không, notebook sẽ tập trung vào thống kê thị giác (điểm ảnh, màu sắc, tần số, độ sắc nét).
2. **Cấu trúc phân chia notebook**: Kế hoạch đề xuất chia thành 4-5 notebook chuyên đề để mỗi file ngắn gọn, tập trung và dễ kiểm tra, thay vì 1 notebook khổng lồ duy nhất. Bạn có đồng ý với cấu trúc module hóa này không?

---

## Proposed Changes

Chúng tôi đề xuất tạo một thư mục mới `eda/` tại gốc dự án với cấu trúc phân tầng như sau:

```text
IT4653_DeepLearning/
├── eda/                                    # [NEW] Thư mục chứa các Jupyter Notebooks EDA
│   ├── README.md                           # [NEW] Hướng dẫn chạy và giải thích mục đích từng notebook
│   ├── 01_dataset_overview_and_splits.ipynb# [NEW] Phân tích phân chia tập, manifest và tính toàn vẹn
│   ├── 02_pixel_and_color_distribution.ipynb # [NEW] Phân tích phân phối màu RGB, độ sáng và tương phản
│   ├── 03_spatial_frequency_and_degradation.ipynb # [NEW] Phân tích miền tần số (FFT) & giải mã suy giảm (Track A vs SPARNetHD)
│   ├── 04_image_quality_and_sharpness.ipynb # [NEW] Phân tích độ sắc nét (Laplacian variance) và biên cạnh
│   └── 05_real_world_lr_domain_gap.ipynb   # [NEW] Khảo sát domain gap giữa ảnh tổng hợp và LR thực tế (WIDER FACE)
```

---

### Chi tiết thiết kế từng Notebook

#### `[NEW] eda/README.md`
* Tóm tắt mục tiêu của bộ notebook EDA.
* Hướng dẫn cài đặt kernel Jupyter (`pip install matplotlib seaborn ipykernel`).
* Hướng dẫn cấu hình đường dẫn ảnh hoặc sử dụng chế độ fallback với ảnh mẫu / synthetic fixture.

---

#### `[NEW] eda/01_dataset_overview_and_splits.ipynb`
* **Mục tiêu**: Khảo sát tổng thể cấu trúc tập dữ liệu CelebAMask-HQ và tính đại diện của phân chia dữ liệu.
* **Nội dung chính**:
  1. Đọc và phân tích `data/splits/manifest.csv` (24.183 Train / 2.993 Val / 2.824 Test).
  2. Kiểm tra checksum SHA-256 của manifest để khẳng định tính bất biến của dữ liệu.
  3. Trực quan hóa tỷ lệ phân chia bằng biểu đồ tròn (Pie chart) và biểu đồ cột (Bar chart).
  4. Hiển thị lưới ảnh ngẫu nhiên từ 3 tập để kiểm tra trực quan tính đồng đều về góc chụp, ánh sáng và bố cục khuôn mặt.
  5. Đánh giá tính độc lập danh tính (identity separation) dựa trên ánh xạ partition CelebA gốc.

---

#### `[NEW] eda/02_pixel_and_color_distribution.ipynb`
* **Mục tiêu**: Khám phá đặc tính không gian màu và giá trị điểm ảnh của ảnh khuôn mặt HR.
* **Nội dung chính**:
  1. Thống kê giá trị pixel 3 kênh Red, Green, Blue: Tính `mean`, `std`, `min`, `max` trên tập dữ liệu.
  2. Vẽ biểu đồ Histogram và KDE (Kernel Density Estimation) cho từng kênh màu.
  3. Phân tích độ sáng (Luminance $Y = 0.299R + 0.587G + 0.114B$) và độ tương phản (Contrast / Standard deviation of luminance).
  4. Xác định các trường hợp biên (outliers): Những khuôn mặt có ánh sáng quá tối (under-exposed) hoặc quá sáng (over-exposed).
  5. Kiểm tra tính chuẩn hóa: Xác nhận tensor đầu vào luôn tuân thủ chặt chẽ khoảng $[0.0, 1.0]$.

---

#### `[NEW] eda/03_spatial_frequency_and_degradation.ipynb`
* **Mục tiêu**: Định lượng chính xác "thông tin nào bị mất" khi hạ độ phân giải và phân tích các dạng suy giảm chất lượng ảnh.
* **Nội dung chính**:
  1. **Phân tích miền tần số (2D Fast Fourier Transform - FFT)**:
     - Biểu diễn phổ biên độ tần số (Magnitude Spectrum) của ảnh HR $256 \times 256$ so với ảnh LR $64 \times 64$.
     - Biểu đồ Radial Power Spectrum Density (PSD) để chứng minh sự biến mất của thành phần tần số cao (chi tiết lông mày, con ngươi, lỗ chân lông).
  2. **So sánh các phương pháp Downsampling**:
     - Đối chứng Bicubic (Antialias) vs Nearest Neighbor vs Bilinear vs Box downsampling.
  3. **Giải mã quá trình suy giảm SPARNetHD-style**:
     - Tách lớp và hiển thị trực quan từng bước suy giảm ngẫu nhiên: *HR gốc $\rightarrow$ Blur (Gaussian/Box/Median/Motion) $\rightarrow$ Downscale trung gian $\rightarrow$ Sensor Noise $\rightarrow$ JPEG Compression artifacts $\rightarrow$ LR cuối*.
     - Phân tích ảnh hưởng của từng mức suy giảm (Mild, Medium, Severe) đối với lượng thông tin còn sót lại.

---

#### `[NEW] eda/04_image_quality_and_sharpness.ipynb`
* **Mục tiêu**: Đánh giá độ sắc nét và cấu trúc biên cạnh trước và sau khi suy giảm.
* **Nội dung chính**:
  1. **Đo độ sắc nét (Blurriness Metric)**:
     - Tính toán phương sai toán tử Laplacian ($\sigma^2_{\text{Laplacian}}$) cho toàn bộ tập ảnh để đo độ nét tự nhiên của khuôn mặt gốc.
     - Biểu đồ phân phối độ nét của tập dữ liệu: Xác định ngưỡng ảnh sắc nét vs ảnh có độ sâu trường ảnh nông (DoF - phông mờ).
  2. **Phân tích bản đồ Gradient / Cạnh (Edge Maps)**:
     - Trích xuất biên cạnh bằng toán tử Sobel / Canny trên ảnh HR và ảnh nội suy Bicubic từ LR.
     - Định lượng mật độ cạnh (Edge energy) bị mất mát ở vùng mắt, mũi, miệng — đây chính là vùng mà các mô hình học sâu cần phải bù đắp phần dư ($\Delta_\theta$).

---

#### `[NEW] eda/05_real_world_lr_domain_gap.ipynb`
* **Mục tiêu**: Khảo sát khoảng cách phân phối (Domain Gap) giữa ảnh suy giảm nhân tạo (In-domain) và ảnh chụp đời thực (Out-of-domain).
* **Nội dung chính**:
  1. Đọc và phân tích file manifest ảnh chụp thật `tools/real_lr_e4c_manifest.json` và `tools/real_lr_native128_extra_manifest.json` (từ WIDER FACE).
  2. Thống kê kích thước khuôn mặt thực tế trong ảnh bối cảnh (từ ~15px đến 63px) so với crop cố định $64 \times 64$ hoặc $128 \times 128$.
  3. So sánh cấu trúc nhiễu: Phân tích sự khác nhau giữa nhiễu Gaussian tổng hợp và nhiễu cảm biến thực tế kết hợp nén JPEG camera.
  4. Trực quan hóa lý do tại sao không thể dùng PSNR/SSIM trên ảnh thực (không có ground-truth HR đồng bộ).
  5. Đánh giá hiện tượng Hallucination (nguy cơ mô hình tự suy đoán sai cấu trúc khuôn mặt khi đầu vào quá mờ).

---

## Verification Plan

### Automated Tests
Sau khi các notebook được xây dựng ở giai đoạn thực thi (sau khi kế hoạch được duyệt):
1. Chạy kiểm tra cú pháp và khả năng chạy thông suốt của các notebook bằng lệnh `pytest` hoặc `nbconvert`:
   ```powershell
   # Kiểm tra chạy headless không lỗi
   jupyter nbconvert --to notebook --execute eda/01_dataset_overview_and_splits.ipynb --stdout > $null
   ```
2. Đảm bảo toàn bộ test suite hiện có của dự án không bị ảnh hưởng:
   ```powershell
   python -m pytest -q
   ```

### Manual Verification
1. Mở các file `.ipynb` trong VS Code / Jupyter Lab và kiểm tra các ô đầu ra (cell outputs).
2. Xác nhận tất cả biểu đồ (Histogram, Scatter, Boxplot, FFT spectrum, Image grids) hiển thị sắc nét, có nhãn trục rõ ràng ($x, y$, title, legend).
3. Thử nghiệm chạy notebook trong chế độ fallback (khi không trỏ tới thư mục 30k ảnh) để đảm bảo người dùng khác tải repo về vẫn chạy được trơn tru.
