# Checkpoint huấn luyện

Bộ lưu trữ gốc gồm 65 checkpoint `.pt` với tổng dung lượng khoảng 4,1 GiB. Các file được quản lý bằng Git LFS dưới `runs/<đợt train>/`. Ngoài trọng số, checkpoint huấn luyện có thể chứa trạng thái optimizer, scheduler và bản trung bình trượt trọng số (EMA).

## Tải checkpoint

Cài [Git LFS](https://git-lfs.com/) rồi chạy `git lfs install`. Để clone mà chưa tải toàn bộ trọng số:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/MHung2005/IT4653_DeepLearning.git
cd IT4653_DeepLearning
```

- Tải ba file dùng cho demo theo [README](../README.md).
- Tải một đợt train, ví dụ `git lfs pull --include="runs/final_baseline/**"`.
- Tải riêng ResUNet sau khi checkpoint có trên nhánh đang dùng bằng `git lfs pull --include="runs/face_res_unet/best.pt"`.
- Tải toàn bộ bằng `git lfs pull`.

Khi train lại, chọn `--checkpoint-dir` mới để tránh ghi đè các mốc đã lưu trữ. Nếu resume pilot ảnh thật, cung cấp đường dẫn dataset của máy hiện tại trong cấu hình. Trường `config.data.images_root` đã được bỏ khỏi bốn checkpoint của pilot này để loại đường dẫn cá nhân.

## Checkpoint dùng trong báo cáo

Cột **Trọng số** ghi bản được nạp để đánh giá. Raw dùng trọng số trực tiếp từ mô hình và EMA dùng trọng số trung bình trượt đã lưu. Dung lượng trong bảng là của cả file checkpoint.

| Tên trong báo cáo | Lớp trong mã nguồn | Đường dẫn | Bước | Trọng số | Dung lượng |
| --- | --- | --- | ---: | --- | ---: |
| Small-ResNet | `ResidualSmall` | `runs/final_baseline/best.pt` | 30.000 | Raw | 5,06 MiB |
| SA-ResNet | `FaceAttnSR` | `runs/final_attention/best.pt` | 30.000 | Raw | 5,10 MiB |
| ResUNet | `FaceResUNet` | `runs/face_res_unet/best.pt` | 28.000 | EMA | 51,75 MiB |
| SwinIR | `FaceSwinIR` | `runs/phase_e3_30k/best.pt` | 30.000 | EMA | 220,58 MiB |
| SwinIR-FT | `FaceSwinIR` | `runs/phase_e4_finetune_5k/checkpoint_step_5000.pt` | 5.000 | EMA | 220,63 MiB |

Checkpoint ResUNet nằm ngoài bộ 65 file ban đầu. Kiểm tra xem file đã có trên nhánh của bạn bằng `git ls-files -- runs/face_res_unet/best.pt`. Bicubic không cần checkpoint.

## Danh mục các đợt huấn luyện và kiểm thử

Các số trong cột mốc định kỳ tương ứng với tên `checkpoint_step_<step>.pt`. Cột `best.pt` và `last.pt` ghi step trong metadata của từng file.

| Thư mục dưới `runs/` | Mốc định kỳ | `best.pt` | `last.pt` |
| --- | --- | ---: | ---: |
| [`final_baseline`](../runs/final_baseline) | 5000, 10000, 15000, 20000, 25000, 30000 | 30000 | 30000 |
| [`final_attention`](../runs/final_attention) | 5000, 10000, 15000, 20000, 25000, 30000 | 30000 | 30000 |
| [`phase_e3_30k`](../runs/phase_e3_30k) | — | 30000 | — |
| [`phase_e4_finetune_5k`](../runs/phase_e4_finetune_5k) | 2000, 3000, 4000, 5000 | 5000 | 5000 |
| [`phase_e4_pilot_1k`](../runs/phase_e4_pilot_1k) | 1000 | 1000 | 1000 |
| [`phase_e2b/pilot_5k_b32`](../runs/phase_e2b/pilot_5k_b32) | 2500, 5000 | 5000 | 5000 |
| [`phase_e2b/profile`](../runs/phase_e2b/profile) | 100, 120 | 120 | 120 |
| [`phase_e2b/gpu_smoke`](../runs/phase_e2b/gpu_smoke) | 18, 20 | 20 | 20 |
| [`phase_e2b/gpu_smoke/ref`](../runs/phase_e2b/gpu_smoke/ref) | 20 | 20 | 20 |
| [`milestone_b_baseline`](../runs/milestone_b_baseline) | 250, 500 | 500 | 500 |
| [`milestone_b_attention`](../runs/milestone_b_attention) | 250, 500 | 500 | 500 |
| [`real_lr_demo/pilot_real`](../runs/real_lr_demo/pilot_real) | 250, 500 | 500 | 500 |
| [`pilot_moca`](../runs/pilot_moca) | 25, 50, 60 | 60 | 60 |
| [`test_pilot`](../runs/test_pilot) | 25, 50, 60 | 60 | 60 |
| [`phase_e_swinir_smoke`](../runs/phase_e_swinir_smoke) | `checkpoint_smoke.pt` (10) | — | — |
| [`smoke_slice`](../runs/smoke_slice) | `checkpoint_vertical_slice.pt` (100) | — | — |
