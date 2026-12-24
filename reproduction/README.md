# Gói tái lập HyTri-Selective (Nhóm 13 CNTT, đề tài 06KH, IT5440)

Thư mục này chứa mọi thứ để chạy lại các số liệu trên **450 build test + 15 build validation** của MFCI-Bench trong tiểu luận, chỉ bằng CPU, không cần API hay GPU. Đầu ra LLM (sinh trên Kaggle) được dùng lại qua cache.

## Yêu cầu
- Python 3.10+, `git`, `curl`, `sha256sum`
- Gói `hytri/` ở gốc kho (đã có sẵn)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e . -r reproduction/requirements.txt
```

## Chạy
```bash
bash reproduction/fetch_data.sh   # tải MFCI-Bench, 3 tệp corpus (có kiểm SHA-256) và cache LLM của 4 mô hình
bash reproduction/run_all.sh      # khoảng 10 phút trên CPU
```

## Từng bước
| Script | Việc làm | Đầu ra |
|---|---|---|
| `extract_val.py` | Lấy 15 build validation (5 mỗi nguồn) từ corpus đầy đủ release v1.0.0 | `data/val15_raw.json` |
| `build_full465.py` | Ghép 450 build test (`data/eval` của MFCI-Bench) và 15 build validation | `data/full_465_builds.json` |
| `verify_repro.py <tag>` | Chạy lại 4 cấu hình, so từng build với kết quả Kaggle trong `results/kaggle/` | in `n_mismatch` (kỳ vọng 0) |
| `run_baselines450.py` | TraceSim, PWOverlap, ReBucket, BuildSheriff | `results/full450_baselines.csv` |
| `rerun_3b.py` | RQ1 trước/sau vá lỗi, phân bố S_semantic, quét ngưỡng cổng, nhóm stack ngắn BugSwarm | `results/buoc3b.json` |
| `bs_ci.py` | Wilcoxon, rank-biserial, bootstrap theo build và theo cụm so với BuildSheriff | in ra màn hình |
| `fig_sem.py`, `fig1.py` | Vẽ Hình 1 và hình phân bố S_semantic | `results/*.png` |
| `selective_v2_same_branch.py` | Selective v2 so với luôn gọi cùng nhánh (Bảng 13b) | `results/exploratory/selv2_same_branch.json` |
| `exploratory_norm_single.py <tag> <norm\|single>` | So các cách chuẩn hóa (Bảng 17) và build con một lỗi (Bảng 16) | `results/exploratory/` |
| `gate_short_stack.py` | Thêm điều kiện stack ngắn vào cổng (Bảng 18) | `results/exploratory/gate_short_stack.json` |
| `build_val_disjoint.py` | Chọn 78 build validation không trùng lỗi gốc với tập test (seed 20261214) | `data/val_disjoint_builds.json`, `results/val_disjoint_selection.json` |
| `val_disjoint_confirm.py` | Thực nghiệm đăng ký trước: chọn cấu hình trên 78 build, chạy test một lần, kiểm P1–P4 (Bảng 19) | `results/val_disjoint/val_disjoint_confirm.json` |

Các script dùng chung `run_rqs_clean.py`, `export_pilot_45.py`, `run_evaluation.py` nằm ở thư mục `scripts/` của kho.

## Đã kiểm tra
Chạy trong một bản sao sạch của kho:
- `full_465_builds.json` sinh ra trùng từng byte với tệp nhóm đã dùng (465 build, 11.772 failure).
- `verify_repro.py qwen`: cả 4 cấu hình khớp 450/450 build với lượt chạy Kaggle, sai khác lớn nhất 0.
- `full450_baselines.csv` trùng từng byte với bản đã dùng trong tiểu luận.

## Dữ liệu và giấy phép
- MFCI-Bench: https://github.com/LiorBroideBGU/MFCI-Bench (commit `9dced35`, release v1.0.0). Xem `DATA_LICENSES.md` của kho đó.
- Cache LLM: tệp `llm_cache_<tag>.json.gz` trong GitHub Release `repro-v1` của kho này. Mô hình: Qwen2.5-Coder-7B-Instruct, gpt-oss-20b, DeepSeek-Coder-V2-Lite-Instruct, Qwen3-Coder-30B-A3B-Instruct; embedding BAAI/bge-large-en-v1.5.
- Các tệp lớn (`data/`, `cache/`, `external/`) không đưa vào git, xem `.gitignore`.
