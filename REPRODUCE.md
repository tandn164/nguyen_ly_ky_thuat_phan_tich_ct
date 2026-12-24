# Tái lập kết quả

Cài đặt trước theo [INSTALL.md](INSTALL.md). Mọi lệnh chạy từ thư mục gốc của kho, trong môi trường ảo đã kích hoạt.

Có ba mức, từ nhanh đến đầy đủ:

| Mức | Thời gian | Cần GPU | Làm gì |
|---|---|---|---|
| 1. Ví dụ nhỏ | dưới 10 giây | không | Chạy HyTri trên một build từ cache LLM đã lưu, so với kết quả Kaggle |
| 2. Tính lại toàn bộ số liệu (Replay) | khoảng 20–30 phút | không | Tính lại mọi bảng, hình và kiểm định từ cache LLM đã lưu |
| 3. Chạy lại LLM (Live) | khoảng 15–20 giờ GPU | có (Kaggle T4) | Sinh lại cache LLM của 4 mô hình |

## Mức 1: ví dụ nhỏ

```bash
python reproduction/scripts/demo_one_build.py                       # build Bears có stack cụt, Qwen2.5-Coder-7B
python reproduction/scripts/demo_one_build.py synthetic_defects4j_0026 deepseek   # build khác, mô hình khác
```

Kết quả mong đợi với lệnh đầu:

```
build synthetic_bears_0409 (Bears-Real), 17 failure, 5 lỗi gốc; độ tin cậy stack = 0.183; bộ lọc độ phức tạp: không
Cổng Selective (conf < 0,3): GỌI LLM
  HyTri-NoLLM                        ARI = 0.8669   (Kaggle đã lưu: 0.8669) khớp
  HyTri+LLM (Default)                ARI = 0.8578   (Kaggle đã lưu: 0.8578) khớp
  Ablation: Default + Min-Max only   ARI = 1.0000   (Kaggle đã lưu: 1.0000) khớp
  HyTri+LLM (Calibrated)             ARI = 1.0000   (Kaggle đã lưu: 1.0000) khớp
KẾT QUẢ: khớp toàn bộ
```

Ví dụ này cho thấy cơ chế chính của bài: build có stack cụt (độ tin cậy 0,18 < 0,3) nên cổng gọi LLM; LLM ở cấu hình mặc định làm kém đi (0,867 → 0,858), chuẩn hóa Min-Max phục hồi và vượt NoLLM (1,000).

## Mức 2: tính lại toàn bộ số liệu từ dữ liệu đã lưu (Replay)

```bash
bash reproduction/run_all.sh                     # mọi kết quả trung gian, bảng và hình
python reproduction/scripts/evidence_check.py    # đối chiếu 19 khẳng định chính với con số trong bài
```

`run_all.sh` chạy lần lượt các script dưới đây. Có thể chạy riêng từng script.

| Bảng/hình trong bài báo (tiểu luận) | Script trong `reproduction/scripts/` | Đầu ra trong `reproduction/results/` |
|---|---|---|
| Dựng dữ liệu 450 test + 15 validation | `extract_val.py`, `build_full465.py` | `../data/full_465_builds.json` |
| Table IV, VI (Bảng 8, 10): 4 mô hình × 7 cấu hình | `verify_repro.py <tag>` | so từng build với `kaggle/<tag>_per_build.csv`, kỳ vọng `n_mismatch=0` |
| Table IV: 4 công cụ nền | `run_baselines450.py` | `full450_baselines.csv` |
| Table III (Bảng 6b): ảnh hưởng của hai lỗi; Fig. 2; Table IX (Bảng 13a) | `rerun_3b.py`, `fig_sem.py`, `fig1.py` | `buoc3b.json`, `dist_*.npz`, `*.png` |
| Wilcoxon, bootstrap theo cụm so với BuildSheriff | `bs_ci.py` | in ra màn hình |
| Table VIII (Bảng 13b): Selective v2 cùng nhánh | `selective_v2_same_branch.py` | `exploratory/selv2_same_branch.json` |
| Table X, XI (Bảng 16, 17): build con một lỗi, các cách chuẩn hóa | `exploratory_norm_single.py <tag> norm|single`, `exploratory_summary.py` | `exploratory/` |
| Bảng 18: cổng stack ngắn | `gate_short_stack.py` | `exploratory/gate_short_stack.json` |
| Table XII (Bảng 19): thực nghiệm đăng ký trước | `build_val_disjoint.py`, `val_disjoint_confirm.py` | `val_disjoint/` |
| Sec. X, Table XIII–XV (Bảng 20–22): không thua kém, lợi ích theo build, cổng lý tưởng | `selective_analysis.py` | `selective_analysis/summary.json`, `per_build_<tag>.csv` |
| Table XVI (Bảng 23, mục 5.8.4): tính độc lập của validation | `val_independence.py` | `selective_analysis/val_independence.json` |
| Fig. 1, 2, 4 của bài báo | `../../bai-bao/figs.py` | `bai-bao/fig/*.pdf` |
| Hồ sơ kiểm chứng | `evidence_check.py` | `Evidence/evidence_check.json` |

Biên dịch bài báo: `cd bai-bao && pdflatex main && pdflatex main` (cần TeX Live có gói IEEEtran).

## Mức 3: chạy lại LLM (Live)

Đầu ra LLM được sinh trên Kaggle (GPU T4 miễn phí) và lưu thành cache. Mức này chỉ cần khi muốn sinh lại cache.

| Lượt chạy | Script (dán vào một notebook Kaggle, bật GPU) | Input cần đính kèm | Đầu ra |
|---|---|---|---|
| 465 build (450 test + 15 validation) | `notebooks/kaggle_full465/hytri_full_<tag>.py` | `full_465_builds.json`, `full450_baselines.csv`, `hytri_code.tar.gz` (nén thư mục gốc kho) | `llm_cache_<tag>.json` |
| 78 build validation đăng ký trước | `notebooks/kaggle_valdisjoint/hytri_valdisjoint_<tag>.py` | `val_disjoint_builds.json` | `llm_cache_<tag>_valdisjoint.json` |

Cấu hình (giống nhau ở mọi lượt): giải mã greedy (nhiệt độ 0, `top_k=1`, seed 0), tối đa 96 token cho chuẩn hóa và 110 token cho hypothesis, không yêu cầu trường reasoning, embedding `BAAI/bge-large-en-v1.5`. Phiên bản mô hình, mã băm GGUF và phiên bản llama.cpp ghi trong đầu mỗi script và trong trường `meta` của cache. Script ghi từng build vào `llm_parts_<tag>.jsonl` nên có thể chạy tiếp khi hết giờ GPU.

Sau khi có cache mới, đặt vào `reproduction/cache/` rồi chạy lại Mức 2. Vì LLM chạy lượng tử hóa trên GPU, cache sinh lại có thể khác vài đầu ra so với bản đã lưu; để tái lập đúng từng số trong bài, dùng cache trên Release `repro-v1` (đã kiểm SHA-256).
