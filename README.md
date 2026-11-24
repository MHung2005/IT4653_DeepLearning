# Deep Learning for Face Super-Resolution

Project thực nghiệm **ảnh mặt đã căn chỉnh, LR 128×128 → HR 512×512**. Mục tiêu là so sánh các kiến trúc thiết kế riêng cho ảnh mặt trên cùng dữ liệu và cùng phép đánh giá. Đây là biến thể của project, không phải tái hiện nguyên cấu hình các paper.

## Tái lập nhanh

Chạy từ thư mục gốc sau khi clone repo.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pytest -q tests
```

- Dữ liệu: [`docs/DATA.md`](docs/DATA.md); phần ảnh CelebAMask-HQ phải tải riêng theo license tác giả, không đóng gói trong repo.
- Trọng số để chạy demo hoặc đánh giá có hướng dẫn riêng. [Cách lấy và xác minh checkpoint](checkpoints/README.md)
- Có thể tái đo các chỉ số trên máy có GPU. [Hướng dẫn tái lập](docs/REPRODUCIBILITY.md) · [Kết quả tham chiếu](results/)

## Thí nghiệm và kết quả

**Track A — ảnh LR tạo bằng Bicubic, số liệu tái lập từ bộ checkpoint `runs/checkpoints/track_a/` và `results/final_test_2824_v1/`**

| Phương pháp trên tập test Bicubic | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Bicubic | 30.98 | 0.8461 | 0.2863 |
| SPARNet-x4 | 29.92 | 0.8220 | 0.2532 |
| HiFaceGAN-x4 | 19.80 | 0.7420 | 0.3223 |
| PSFRGAN-x4 | 32.66 | 0.8780 | 0.1885 |

**Track B — ảnh LR suy giảm tổng hợp** đánh giá các checkpoint từ thí nghiệm Bicubic trên tập validation, fine-tune mỗi mô hình và chọn checkpoint theo LPIPS trên validation. Bước đánh giá cuối dùng cùng 2,824 ảnh HR ở mỗi mức; số liệu tái lập từ `results/track_b_b4_v1/reports/b4_final_test_report.json`.

| Phương pháp trên tập test suy giảm (trung bình ba mức) | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Bicubic | 27.75 | 0.7478 | 0.4825 |
| SPARNet-x4 | 28.03 | 0.7639 | 0.3483 |
| HiFaceGAN-x4 | 19.47 | 0.6724 | 0.4447 |
| PSFRGAN-x4 | **29.01** | **0.7872** | **0.2942** |

CelebAMask-HQ có 24.183 ảnh train, 2.993 ảnh validation và 2.824 ảnh test. [Danh sách validation cố định](benchmarks/celebahq_val_256.json) dùng 256 ID. PSFRGAN 21k là checkpoint tốt nhất trong các mốc đã đo; Xem thêm [giao thức ban đầu](docs/EXPERIMENT_PROTOCOL.md).

## Cấu trúc code

| Thư mục | Vai trò |
| --- | --- |
| `face_sr/` | Adapter mô hình, dataset, suy luận và metric dùng chung. |
| `face_sr/models/` | Mã nguồn kiến trúc HiFaceGAN, SPARNet và PSFRGAN được nhúng sẵn, kèm license và revision gốc. |
| `face_sr/hifacegan.py`, `face_sr/sparnet.py`, `face_sr/psfrgan.py` | Adapter trỏ đến `face_sr/models/` (hàm `upstream` cũ chỉ giữ signature). |
| `tools/` | Lệnh chuẩn bị dữ liệu, train, đánh giá và tổng hợp kết quả. |
| `cloud/` | Các lệnh chạy trên Modal cho huấn luyện, đánh giá và chẩn đoán HiFaceGAN. |
| `benchmarks/`, `tests/`, `results/` | ID cố định, kiểm thử, và bản ghi kết quả tái lập. |
| `checkpoints/` | Bản mô tả + hướng dẫn download/verify checkpoint. |

## Chuẩn bị dữ liệu

`data/manifest.csv` là split cố định của experiment; `data/sources.json` đọc từ `data/CelebAMask-HQ/CelebA-HQ-img`. Chạy:

```bash
python -m tools.build_pairs \
  --manifest data/manifest.csv --sources data/sources.json \
  --output-dir data/pairs_celebahq_128_512_v1 --workers 4
python -m tools.build_pairs \
  --manifest data/manifest.csv --sources data/sources.json \
  --benchmark benchmarks/celebahq_test_2824.json \
  --output-dir data/benchmarks/celebahq_test_2824_pairs --workers 4
python -m tools.build_pairs \
  --manifest data/manifest.csv --sources data/sources.json \
  --benchmark benchmarks/celebahq_val_256.json \
  --output-dir data/benchmarks/celebahq_val_256_pairs --workers 4
python -m tools.build_face_masks \
  --manifest data/manifest.csv \
  --annotations data/CelebAMask-HQ/CelebAMask-HQ-mask-anno \
  --output data/celebamaskhq_labels_512 --workers 4
```

Nếu người dùng quen data nằm ở đường dẫn khác, dùng `--source-root` hoặc sửa `data/sources.json`. Ảnh/mask của CelebAMask-HQ không nằm trong repo theo license tác giả.

## Checkpoint

Đăng nhập bằng tài khoản GitHub có quyền xem repo và tải bảy tệp về cùng một thư mục. Sau đó nhập chúng vào `runs/checkpoints/` và kiểm tra checksum. [GitHub Release checkpoints-v1](https://github.com/MHung2005/IT4653_DeepLearning/releases/tag/checkpoints-v1) · [Hướng dẫn checkpoint](checkpoints/README.md)

```bash
python -m tools.fetch_checkpoints --source-dir "/duong-dan/thu-muc-checkpoint"
python -m tools.fetch_checkpoints --verify-only
```

## Chạy đánh giá

Ví dụ sau đánh giá SPARNet trên tập Bicubic của Track A.

```bash
python -m tools.evaluate --pairs data/benchmarks/celebahq_test_2824_pairs \
  --split test --method sparnet --checkpoint runs/checkpoints/track_a/sparnet_25k.pt \
  --output runs/reproduce/sparnet_test2824.csv --lpips --workers 4
```

Để đánh giá Track B, tạo ba bộ `test_mild`, `test_medium` và `test_severe` rồi chạy cả bốn phương pháp trên mỗi mức. [Lệnh tạo bộ test, đánh giá và tính trung bình ba mức](docs/REPRODUCIBILITY.md#track-b-on-the-three-degraded-test-sets)

## Chạy thí nghiệm suy giảm tổng hợp trên Modal

Phần này ghi lại quy trình tham chiếu trên Modal. Để tái đo các chỉ số bằng checkpoint trên máy riêng, dùng [hướng dẫn chạy cục bộ](docs/REPRODUCIBILITY.md#2-quick-evaluation-path).

Chạy từ thư mục gốc của repo. Các lệnh dùng gói do `python -m tools.package_code` tạo, cùng dữ liệu và checkpoint trên các volume của project.

| Bước | Lệnh |
| --- | --- |
| Chuẩn bị benchmark và hiệu chỉnh hệ số loss | `modal run -m cloud.prepare_degraded_benchmarks::app.main --mode b1_1` |
| Chạy thử trên GPU sau khi hiệu chỉnh | `modal run -m cloud.prepare_degraded_benchmarks::app.main --mode b1_2` |
| Đánh giá trên validation trước khi fine-tune | `modal run -m cloud.validate_before_finetuning::app.main` |
| Fine-tune và chọn checkpoint theo LPIPS trên validation | `modal run -m cloud.finetune_on_degraded_faces::app.main` |
| Xác minh checkpoint và tạo tệp khóa trước B4 | `modal run -m cloud.b4_preflight_lock::app.main` |
| Đánh giá checkpoint đã chọn trên tập test | `modal run -m cloud.evaluate_degraded_test::app.main` |

Bước xác minh tạo `runs/track_b_b3_v1/reports/b4_preflight_modal_lock.json` trên máy. Bước đánh giá cuối dùng tệp này để kiểm tra checkpoint trên volume Modal.

## Kaggle T4

[Notebook pilot](kaggle/Face_SR_Pilot.ipynb) dùng một GPU T4 để tạo 256 cặp validation, train 200 bước cho mỗi generator SPARNet-x4 và HiFaceGAN-x4 từ ảnh nguồn JPEG đọc trực tiếp, rồi đánh giá trên benchmark. Nó không cần lưu 30.000 cặp PNG (~10 GB) trong phiên Kaggle. Mã nguồn được nhúng sẵn trong notebook. Tạo lại notebook khi code thay đổi bằng `python -m tools.package_code && python -m tools.make_kaggle_notebook`. Notebook chỉ cần một input dữ liệu: thư mục ảnh `CelebA-HQ-img` chứa `0.jpg` đến `29999.jpg`; không cần upload mask/annotation/cặp LR-HR/ZIP mã nguồn. [Điều kiện CelebAMask-HQ của tác giả](https://github.com/switchablenorms/CelebAMask-HQ#dataset-agreement) hạn chế sao chép và phân phối tập ảnh.

## Mã nguồn các mô hình và bản quyền

Mã nguồn các kiến trúc được nhúng trực tiếp trong [`face_sr/models/`](face_sr/models/), bao gồm tệp `LICENSE` và revision gốc của từng mô hình. Xem [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Góc đóng góp của project được mô tả riêng ở [`docs/FACE_MODEL_REVIEW.md`](docs/FACE_MODEL_REVIEW.md): luồng đóng gói dữ liệu bên ngoài, đóng gói người dùng cuối bằng Modal/Kaggle, các bước B1–B4, cấu trúc repo, metric đo PSNR/SSIM/LPIPS và những điểm tái lập kỹ thuật. Repo hiện tại không cấp license riêng cho code project ngoài các tệp `LICENSE` của model.

## Demo Gradio cục bộ

Ứng dụng trình diễn tại [`demo/app.py`](demo/app.py), nạp checkpoint từ `runs/checkpoints/`, dataset và ảnh thử nghiệm người dùng nằm ngoài Git (`runs/`, `*.pt` trong `.gitignore`).

```bash
python demo/app.py --track track_b --device auto --headless-verify
python demo/app.py --track track_a --device auto --headless-verify
python demo/app.py --track track_b --device auto --port 7860
```

## Báo cáo kỹ thuật PDF

Mã nguồn LaTeX và các hình dùng để biên dịch đã có trong `reports/`. Từ thư mục gốc, chạy các lệnh sau với `latexmk` và bộ LaTeX có hỗ trợ tiếng Việt.

```bash
cd reports
latexmk -pdf -interaction=nonstopmode -halt-on-error IT4653_FaceSR_Report.tex
```

Xem [PDF đã biên dịch](reports/IT4653_FaceSR_Report.pdf) và [hướng dẫn tái tạo các hình từ dữ liệu và checkpoint](docs/REPRODUCIBILITY.md#9-build-the-report).

## Tài liệu tái lập

- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md): lệnh chính xác để đánh giá, train, chạy Modal và kiểm tra bản quyền/hash.
- [`docs/DATA.md`](docs/DATA.md): nguồn dữ liệu, split và recipe, lệnh rebuild các cặp PNG.
- [`results/MANIFEST.json`](results/MANIFEST.json): snapshot nhỏ của các báo cáo/CSV đã xuất.
- [`checkpoints/manifest.json`](checkpoints/manifest.json): mô tả từng checkpoint và SHA-256.

## Kiểm thử

```bash
python -m pytest -q tests
python -m tools.package_code
```

Mô hình nhúng giữ tên gọi upstream + revision gốc, luôn export metadata `UPSTREAM_COMMIT`, và trạng thái `model_state` có thể load strict vào các bản checkpoint dự án cũ.
