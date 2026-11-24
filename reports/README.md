# Báo cáo IT4653 Face-SR

Bản báo cáo dùng lớp LaTeX `report` khổ A4, chữ 12 pt, tiếng Việt T5, lề 2,5 cm và giãn dòng 1,5. Tệp chính là `IT4653_FaceSR_Report.tex`; nội dung nằm trong `chapters/chapter1.tex` đến `chapters/chapter5.tex`. Các hình dùng trong PDF nằm ở `images/`.

Biên dịch từ thư mục `reports/` bằng pdfLaTeX (cần các gói TeX được khai báo trong tệp chính):

```bash
pdflatex -interaction=nonstopmode -halt-on-error IT4653_FaceSR_Report.tex
pdflatex -interaction=nonstopmode -halt-on-error IT4653_FaceSR_Report.tex
```

Ba sơ đồ kiến trúc ở Chương 2 được vẽ bằng TikZ trong `figures/` và biên dịch trực tiếp cùng báo cáo. `build_figures.py` dựng hình pipeline và các hình kết quả từ artifact cục bộ. `build_paired_example.py` dựng lại hình minh họa LR--HR từ ảnh chân dung CC0 trong `assets/` và ba checkpoint của gói demo. Các hình kết quả đã xuất sẵn trong `images/`, nên người đọc chỉ cần LaTeX để biên dịch báo cáo.

Hình LR thật không có HR là crop CC0 từ [Street Crowd](https://commons.wikimedia.org/wiki/File:Street_Crowd.jpg) của Yann Kemper. Ví dụ có HR dùng [Bodor portre](https://commons.wikimedia.org/wiki/File:Bodor_portre.jpg) của Lillart (CC0 1.0). Hai ví dụ CC0 không góp vào trung bình validation/test. Báo cáo cũng có một lưới kết quả minh họa từ tập test CelebAMask-HQ.
