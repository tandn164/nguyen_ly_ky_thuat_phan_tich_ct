# hytri/ — mã gốc của HyTri (bản đã vá)

Thư mục này chứa mã nguồn **HyTri** của Broide, Mordoch và Stern (ASE 2026, doi:10.1145/3832783.3837467), phát hành theo giấy phép **MIT** (xem `LICENSE` và `pyproject.toml`). Bản quyền mã gốc thuộc về các tác giả HyTri.

- Nguồn: liên kết gói tái lập trong bài HyTri (https://tinyurl.com/HyTriageV1), đưa nguyên trạng vào kho này ở commit `45baa5d` (28/11/2026; mã băm cây Git của thư mục `4c85086b06ce343b8454df2bcfcb56c634a269e1`).
- Nhóm 13 CNTT (đề tài 06KH, IT5440) chỉ sửa ba chỗ, tất cả ở commit `de98f07` (xem `git diff 45baa5d de98f07 -- hytri/`):
  1. `llm/openai_client.py`: thêm hàm `_call_openai()` bị thiếu.
  2. `ensemble/pipeline.py`: thêm khóa `diff_line` và dùng đúng bảy trọng số công bố trong bài.
  3. `similarity/semantic.py`: thêm tùy chọn `calibration_mode="minmax"`; mặc định giữ hành vi gốc.
- Hai lỗi đầu đã được báo cho tác giả: https://github.com/LiorBroideBGU/MFCI-Bench/issues/1

Các phần sửa của nhóm cũng phát hành theo giấy phép MIT.
