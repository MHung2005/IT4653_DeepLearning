# Lưu trữ: Hướng Dẫn Chấm Điểm A/B Ẩn Tên Model (E3 vs 5k)

Tài liệu này ghi lại một phương án đánh giá trước đây. Dự án hiện dùng các trang so sánh **có ghi tên model** trong `runs/final_real_lr_gallery/`; không có kết quả chấm mù nào được báo cáo. Xem `docs/PHASE_E_FINAL_REPORT.md`.

## 1. Mục Đích & Nguyên Tắc Bảo Mật
- **Mục đích:** Đánh giá chất lượng phục hồi khuôn mặt thực tế giữa hai mô hình (**Model A** và **Model B**) trên 30 ảnh crop native 64×64 từ tập WIDER FACE (`tools/real_lr_e4c_manifest.json`), không có ground-truth HR.
- **Bảo mật (Đánh giá A/B ẩn tên model với người chấm - Blinded Pairwise Review):**
  - Người chấm (Reviewer) hoàn toàn không biết Model A hay B tương ứng với checkpoint E3 hay 5k. Thứ tự A/B đã được hoán đổi ngẫu nhiên và cân bằng chính xác 15/15 theo seed bí mật.
  - Tên tệp, nhãn hiển thị và cấu trúc thư mục reviewer không chứa bất kỳ manh mối nào về checkpoint.
  - **Answer key được lưu trữ riêng biệt ngoài thư mục reviewer** (`runs/real_lr_e4c/blind_evaluation_keys/`) và chỉ được mở sau khi tất cả người chấm đã lưu/nộp phiếu chấm hoàn chỉnh.

## 2. Quy Trình Chấm Nhóm Độc Lập (Recommended Group Protocol)
1. **Ít nhất 2 người chấm độc lập:** Mỗi reviewer tự chấm toàn bộ 30 mẫu mà không thảo luận hay xem điểm của nhau trong lúc chấm.
2. **Khóa phiếu chấm trước khi mở đáp án:** Thu thập và lưu trữ bản sao phiếu chấm (`scoring_sheet.csv` hoặc `scoring_sheet.md`) của từng người trước khi giải mã answer key.
3. **Lưu ý thống kê mẫu:** 30 crop này đến từ khoảng 20 ảnh chụp gốc (một số ảnh chứa 2 khuôn mặt). Vì vậy, khi phân tích kết quả, không xem 30 phiếu là 30 cảnh hoàn toàn độc lập.

## 3. Các Tiêu Chí Đánh Giá (Điền: A, B, hoặc Hòa)
Với mỗi mẫu ảnh gồm 4 cột `[LR Input (Nearest) | Bicubic (4x) | Model A | Model B]`:

1. **Độ rõ nét khuôn mặt (Face Clarity):**
   - Các chi tiết đặc trưng (mắt, con ngươi, sống mũi, khóe môi, chân mày) có sắc nét, tách bạch không? Có bị mờ đục hoặc bết màu không?
2. **Độ trung thành với cấu trúc LR (LR Fidelity):**
   - Hình thái khuôn mặt, hướng nhìn, góc mặt, bóng sáng có nhất quán với ảnh LR gốc không? Có bị biến dạng nhân dạng hoặc suy đoán sai cấu trúc không?
3. **Ít artifact hơn (Fewer Artifacts):**
   - Bề mặt da có mịn màng tự nhiên không? Có bị nhiễu hạt gợn (ringing), vệt ô vuông nén JPEG (blocking), hay viền răng cưa giả không?
4. **Lựa chọn tổng thể (Overall Preference):**
   - Mô hình nào mang lại kết quả tổng thể hài hòa, tự nhiên và đáng tin cậy nhất cho khuôn mặt này?
5. **Ghi chú (Notes):**
   - Ghi lại các điểm dị thường nếu có (ví dụ: "A nét mắt nhưng da sần", "B mịn da nhưng mất chi tiết môi").
