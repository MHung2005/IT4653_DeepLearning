# Đóng góp vào project

## Quy trình ngắn

1. Tạo nhánh theo mục đích: `feature/...`, `fix/...`, `docs/...` hoặc `refactor/...`.
2. Giữ mỗi commit giải quyết một nhóm thay đổi rõ ràng.
3. Không commit dataset, log, token hoặc đường dẫn cá nhân.
4. Chạy test và `git diff --check` trước khi push.

## Nguyên tắc kỹ thuật

- Ưu tiên config YAML thay vì hard-code hyperparameter trong runner.
- Tái sử dụng `face_sr.checkpoints` và `face_sr.training_setup`; không nhân bản logic resume.
- Mọi kết quả định lượng phải ghi split, degradation, weights raw/EMA và metric protocol.
- Test logic dễ hỏng (shape, strict reload, split leakage, deterministic degradation), không thêm test chỉ để tăng số lượng.
- Giữ API cũ nếu script nghiệm thu đang dùng; nếu buộc phải đổi, cập nhật đồng thời tool, test và docs.

## Không đưa lên Git

Dataset, gói nộp và artifact phát sinh trong `runs/` được Git bỏ qua theo mặc định. Các checkpoint của nhóm trong [danh mục lưu trữ](docs/CHECKPOINTS.md) được theo dõi bằng Git LFS. Trước commit, luôn kiểm tra:

```bash
git status --short
git diff --check
```

