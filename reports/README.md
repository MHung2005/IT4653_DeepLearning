# Báo cáo IT4653

`IT4653_FaceSR_Report.pdf` là bản nộp 10 trang bằng tiếng Việt. Bản nguồn nằm ở `IT4653_FaceSR_Report.tex`; các hình đã xuất nằm trong `figures/` để có thể biên dịch lại mà không cần dataset hoặc checkpoint.

```bash
cd reports
xelatex -interaction=nonstopmode -halt-on-error IT4653_FaceSR_Report.tex
xelatex -interaction=nonstopmode -halt-on-error IT4653_FaceSR_Report.tex
```

Hình biểu đồ được dựng từ số liệu validation trong `runs/phase_e4_finetune_5k/benchmark_eval/step_5000/`. Hình ảnh thật là crop CC0 từ [Street Crowd](https://commons.wikimedia.org/wiki/File:Street_Crowd.jpg) của Yann Kemper cùng đầu ra E3/5k đã đóng băng. `build_figures.py` dùng các artifact nội bộ này để tạo lại hình; bản PDF và các hình trong thư mục này đã tự chứa đủ cho việc xem và biên dịch báo cáo.

Ảnh CelebAMask-HQ và WIDER FACE không được nhúng vào PDF.
