# Checkpoint huấn luyện

Kho lưu trữ có 65 checkpoint `.pt` của nhóm, tổng dung lượng khoảng 4,1 GiB. Các file được lưu qua Git LFS theo đường dẫn `runs/<đợt train>/` mà demo và công cụ đánh giá sử dụng. Checkpoint giữ trọng số và trạng thái huấn luyện đã lưu, gồm EMA nếu đợt train có bật EMA.

## Tải checkpoint

Cài [Git LFS](https://git-lfs.com/) rồi chạy `git lfs install`. Để clone mà chưa tải toàn bộ trọng số:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/MHung2005/IT4653_DeepLearning.git
cd IT4653_DeepLearning
```

- Tải ba file dùng cho demo theo [README](../README.md).
- Tải một đợt train, ví dụ `git lfs pull --include="runs/final_baseline/**"`.
- Tải toàn bộ bằng `git lfs pull`.

Khi train lại, chọn `--checkpoint-dir` mới để tránh ghi đè các mốc đã lưu trữ. Nếu resume pilot ảnh thật, cung cấp đường dẫn dataset của máy hiện tại trong cấu hình. Trường `config.data.images_root` đã được bỏ khỏi bốn checkpoint của pilot này để loại đường dẫn cá nhân.

## Danh mục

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
