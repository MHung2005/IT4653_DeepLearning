# Báo cáo IT4653 Face-SR

Bản báo cáo dùng lớp LaTeX `report` khổ A4, chữ 12 pt, tiếng Việt T5, lề 2,5 cm và giãn dòng 1,5. Tệp chính là `IT4653_FaceSR_Report.tex`; nội dung nằm trong `chapters/chapter1.tex` đến `chapters/chapter5.tex`. Các hình dùng trong PDF nằm ở `images/`.

Biên dịch từ thư mục `reports/` bằng pdfLaTeX (cần các gói TeX được khai báo trong tệp chính):

```bash
pdflatex -interaction=nonstopmode -halt-on-error IT4653_FaceSR_Report.tex
pdflatex -interaction=nonstopmode -halt-on-error IT4653_FaceSR_Report.tex
```

`build_figures.py` có thể dựng lại sơ đồ kiến trúc và pipeline; biểu đồ validation và hình LR thật cần artifact nội bộ trong `runs/`. `build_paired_example.py` dựng lại hình minh họa LR--HR từ ảnh chân dung CC0 trong `assets/` và ba checkpoint của gói demo. PDF cùng các hình đã xuất được đóng gói sẵn, nên người đọc không cần dataset hay checkpoint để biên dịch báo cáo.

Hình LR thật không có HR là crop CC0 từ [Street Crowd](https://commons.wikimedia.org/wiki/File:Street_Crowd.jpg) của Yann Kemper. Hình có HR dùng [Bodor portre](https://commons.wikimedia.org/wiki/File:Bodor_portre.jpg) của Lillart (CC0 1.0). Hai hình minh họa không góp vào trung bình validation/test. Ảnh CelebAMask-HQ và WIDER FACE không được nhúng vào PDF.
