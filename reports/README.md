# Báo cáo IT4653

`IT4653_FaceSR_Report.pdf` là bản báo cáo tiếng Việt để nộp. Bản nguồn nằm ở `IT4653_FaceSR_Report.tex`; các hình đã xuất nằm trong `figures/` để có thể biên dịch lại mà không cần dataset hoặc checkpoint.

```bash
cd reports
xelatex -interaction=nonstopmode -halt-on-error IT4653_FaceSR_Report.tex
xelatex -interaction=nonstopmode -halt-on-error IT4653_FaceSR_Report.tex
```

Hình biểu đồ được dựng từ số liệu validation trong `runs/phase_e4_finetune_5k/benchmark_eval/step_5000/`. Hình LR thật không có HR là crop CC0 từ [Street Crowd](https://commons.wikimedia.org/wiki/File:Street_Crowd.jpg) của Yann Kemper cùng đầu ra E3/5k đã đóng băng. `build_figures.py` dùng các artifact nội bộ này để tạo lại hình.

Sơ đồ kiến trúc `figures/architecture_overview.png` được dựng bằng hàm `architecture_overview()` trong `build_figures.py` và không cần dữ liệu hay checkpoint.

Hình có HR dùng ảnh chân dung [Bodor portre](https://commons.wikimedia.org/wiki/File:Bodor_portre.jpg) của Lillart (CC0 1.0). Ảnh nguồn nằm trong `assets/`; `build_paired_example.py` crop HR cố định, tạo LR bằng Track A, nạp ba checkpoint thật và ghi PSNR của chính bức ảnh đó:

```bash
python reports/build_paired_example.py
```

Các hình đã xuất và PDF tự chứa đủ để xem hoặc biên dịch báo cáo mà không cần dataset hoặc checkpoint. Ví dụ CC0 chỉ để minh họa, không góp vào trung bình validation/test.

Ảnh CelebAMask-HQ và WIDER FACE không được nhúng vào PDF.
