# Cài đặt

Toàn bộ phân tích trong bài báo và tiểu luận chạy bằng **CPU**, không cần GPU, không cần khóa API. Đầu ra LLM đã được lưu sẵn (cache) trên GitHub Release `repro-v1` kèm mã SHA-256.

## Yêu cầu

| Thành phần | Phiên bản đã kiểm tra | Ghi chú |
|---|---|---|
| Hệ điều hành | Linux x86_64 | macOS và Windows (WSL hoặc Git Bash cho các tệp `.sh`) dùng được với cùng các bước |
| Python | 3.13.18 | `pyproject.toml` yêu cầu ≥ 3.10 |
| git, curl, gunzip, sha256sum | bản bất kỳ | dùng trong `reproduction/fetch_data.sh` |
| Dung lượng | khoảng 400 MB | mã, dữ liệu MFCI-Bench và cache LLM sau khi giải nén |
| Mạng | github.com | tải MFCI-Bench (commit `9dced35`) và cache LLM |

Phiên bản thư viện tối thiểu ở `reproduction/requirements.txt`. Phiên bản chính xác của lần kiểm tra trên máy sạch ở `reproduction/requirements-lock.txt` (numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, pydantic 2.14.4, zstandard 0.26.0, hdbscan 0.8.44, rank-bm25 0.2.2, matplotlib 3.11.2).

## Các bước

```bash
git clone https://github.com/tandn164/nguyen_ly_ky_thuat_phan_tich_ct
cd nguyen_ly_ky_thuat_phan_tich_ct
python3 -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -e . -r reproduction/requirements.txt
# hoặc đúng phiên bản đã kiểm tra:
# pip install -e . -r reproduction/requirements-lock.txt
bash reproduction/fetch_data.sh            # tải dữ liệu và cache, tự kiểm SHA-256
python reproduction/scripts/extract_val.py
python reproduction/scripts/build_full465.py
```

Kiểm tra cài đặt thành công:

```bash
python reproduction/scripts/verify_repro.py qwen
```

Kết quả mong đợi: bốn dòng, mỗi dòng có `matched=450 ... n_mismatch=0`.

## Đã kiểm tra trên máy sạch

Ngày 17/12/2026, trên một máy Linux khác với máy phát triển: clone mới từ GitHub, tạo môi trường ảo mới, chạy đúng các lệnh trên. Toàn bộ quá trình cài đặt, tải dữ liệu và `verify_repro.py qwen` mất khoảng 1 phút, cho `n_mismatch=0` ở cả bốn cấu hình. Cảnh báo duy nhất (`typer ... does not provide the extra 'all'`) không ảnh hưởng kết quả.

## Chạy lại LLM (không bắt buộc, cần GPU)

Chỉ cần khi muốn sinh lại cache thay vì dùng bản đã lưu. Xem mục "Chế độ Live" trong [REPRODUCE.md](REPRODUCE.md).
