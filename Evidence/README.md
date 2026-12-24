# Hồ sơ kiểm chứng kết quả khoa học (Evidence)

Bảng dưới đối chiếu từng khẳng định chính của bài báo (`bai-bao/main.pdf`) và tiểu luận với dữ liệu nguồn và chương trình tái lập. Cột "Tính lại" do `reproduction/scripts/evidence_check.py` sinh ra: script đọc kết quả đã lưu, tính lại con số và so với con số in trong bài. Lần chạy ngày 23/12/2026: **19/19 khẳng định khớp** (thêm 16 đến 19 theo góp ý ngày 23/12). Kết quả máy đọc được: [evidence_check.json](evidence_check.json).

```bash
bash reproduction/run_all.sh                       # tính lại mọi kết quả trung gian từ cache
python reproduction/scripts/evidence_check.py      # in PASS/FAIL cho từng khẳng định
```

## 1. Bảng đối chiếu khẳng định và bằng chứng

| STT | Khẳng định khoa học | Bảng/hình trong bài | Dữ liệu nguồn | Chương trình tái lập | Tính lại | Trạng thái kiểm chứng |
|---|---|---|---|---|---|---|
| 1 | 450 build test, 11.304 failure; Bears-217 có trong 30 build và chiếm 66% failure Bears; Bears-43 có trong 55 build | Table I; Threats | `MFCI-Bench data/eval @9dced35` | `build_full465.py` | 450; 11304; 30; 66%; 55 | Đã kiểm chứng |
| 2 | HyTri-NoLLM 0,7044 vượt BuildSheriff 0,6174 (+0,087) | Table IV; Abstract | `results/kaggle/*_per_build.csv; full450_baselines.csv` | `verify_repro.py; run_baselines450.py; bs_ci.py` | 0.7044 / 0.6174 | Đã kiểm chứng |
| 3 | Khi chưa vá lỗi _call_openai, ARI chỉ 0,558–0,559 | Table III | `cache LLM 465 build` | `rerun_3b.py` | 0.5584–0.5590 | Đã kiểm chứng |
| 4 | LLM cục bộ ở cấu hình mặc định: ARI 0,6805–0,7147, không mô hình nào khác NoLLM có ý nghĩa sau Holm | Table IV; Sec. V | `results/kaggle` | `verify_repro.py; evidence_check.py` | 0.6805–0.7147; p chưa hiệu chỉnh nhỏ nhất 0.040, sau Holm ≥ 0.079 | Đã kiểm chứng; lưu ý p chưa hiệu chỉnh của một mô hình là 0,04 |
| 5 | Calibrated 0,7196–0,7227, hơn NoLLM +0,015 đến +0,018 | Table IV, VI | `results/kaggle` | `verify_repro.py; rerun_3b.py` | 0.7196–0.7227; +0.015–+0.018 | Số liệu khớp; cấu hình Calibrated trùng lựa chọn trên validation 15 build chỉ ở gpt-oss-20b |
| 6 | Cổng Selective gọi LLM ở 27,6% build, thời gian trung bình khoảng một nửa | Table VII | `results/kaggle (latency_sec)` | `selective_v2_same_branch.py` | 27.6%–27.6%; 0.48–0.52 | Đã kiểm chứng |
| 7 | Selective v2 so với luôn gọi cùng nhánh: −0,0083 đến +0,0022; DeepSeek kém có ý nghĩa (Holm 0,005) | Table VIII | `results/kaggle` | `selective_v2_same_branch.py` | -0.0083…+0.0022; Holm 0.005 | Đã kiểm chứng |
| 8 | 1.741 build con một lỗi, 930 (53,4%) bị bộ lọc gom; Min-Max tách sai thêm 27–32 build con so với Default | Table X | `cache LLM 465 build` | `exploratory_norm_single.py single` | 1741; 930; 27–32 | Thăm dò (làm sau khi xem test) |
| 9 | z-score + sigmoid không thấp hơn Min-Max ở mô hình nào, cao hơn có ý nghĩa ở 2/4 | Table XI | `cache LLM 465 build` | `exploratory_norm_single.py norm; exploratory_summary.py` | 0 thấp hơn; 2/4 | Thăm dò (làm sau khi xem test) |
| 10 | Thêm điều kiện stack ngắn vào cổng: −0,001 đến +0,002, không có ý nghĩa (p ≥ 0,30) | Sec. VII | `cache LLM 465 build` | `gate_short_stack.py` | -0.0008…+0.0019; p ≥ 0.30 | Thăm dò (làm sau khi xem test) |
| 11 | Thực nghiệm đăng ký trước: P1–P3 không bị bác bỏ (LLM hơn NoLLM +0,015 đến +0,036), P4 không đạt (1/4) | Table XII | `cache LLM 78 build validation + 465 build` | `val_disjoint_confirm.py` | P1 bác bỏ=False, P2=False, P3=False, P4 1/4; +0.015–+0.036 | Số liệu khớp; giả thuyết viết trước (commit 7e61564) nhưng khi viết đã biết kết quả test của cấu hình tương tự (sai lệch 7) |
| 12 | Kiểm định không thua kém (δ = 0,01, theo cụm lỗi gốc): Selective v2 không thua kém ở 2/4 mô hình | Sec. X | `cache LLM 465 build` | `selective_analysis.py` | 2/4 | Phân tích lại sau khi xem test (thăm dò) |
| 13 | Cổng thu 61–75% lợi ích của cổng lý tưởng; AUC 0,77–0,82 toàn tập, 0,62–0,67 trong Bears | Sec. X | `cache LLM 465 build` | `selective_analysis.py` | 61%–75%; 0.77–0.82; 0.62–0.67 | Phân tích lại sau khi xem test (thăm dò) |
| 14 | Validation 15 build trùng 14/29 lỗi gốc Bears với test; validation 78 build không trùng lỗi gốc nào nhưng không build Bears nào có độ tin cậy stack < 0,3 | Threats; Sec. IX–X | `MFCI-Bench + val_disjoint_builds.json` | `val_independence.py` | 14/29; 0; 0 | Đã kiểm chứng |
| 15 | Số đầu ra LLM không đọc được (fallback): 7–166 signature, 56–416 hypothesis | Table II; Threats | `cache LLM 465 build` | `evidence_check.py` | 7–166; 56–416 | Đã kiểm chứng |
| 16 | Trên 78 build mới, cổng không gọi LLM lần nào: Selective = NoLLM = 0,6796, mất 0,015 đến 0,044 ARI | Table XV; Abstract | `cache LLM 78 build validation` | `final_review_analysis.py` | 0 lần gọi; 0.6796; 0.015–0.044 | Thăm dò (phân tích sau, tập nhỏ) |
| 17 | Ở BugSwarm, Selective v2 kém luôn gọi cùng nhánh 0,007 đến 0,010 và không mô hình nào đạt biên 0,01 | Table XIV | `cache LLM 465 build` | `final_review_analysis.py` | -0.0097…-0.0072; 0/4 | Phân tích lại sau khi xem test (thăm dò) |
| 18 | Selective v2 giữ lại 103%, 114%, 82%, 83% lợi ích của cấu hình luôn gọi; biên 0,01 bằng 60–66% (Calibrated) và 22–34% (Min-Max only) lợi ích đó | Table XIII; Sec. X | `cache LLM 465 build` | `final_review_analysis.py` | 103/114/82/83%; 66/60/22/34% | Phân tích lại sau khi xem test (thăm dò) |
| 19 | Cả 12 cấu hình của lưới đều hơn NoLLM trên test (+0,009 đến +0,053) và trên 78 build mới (+0,002 đến +0,055) | Sec. IX; preregistration mục 6 | `cache LLM 78 build validation + 465 build` | `val_disjoint_confirm.py` | 48/48 và 48/48; +0.009–+0.053; +0.002–+0.055 | Số liệu khớp; cho thấy P1 và P3 gần như không thể sai |

Phân loại trạng thái. Hai câu hỏi được tách riêng: (a) số liệu tính lại có khớp không, (b) cấu hình có được chọn trên validation trước khi xem test không.
- **Đã kiểm chứng**: (a) số liệu tính lại khớp. Ở các dòng ghi thêm, (b) được nêu rõ; ví dụ dòng 5: cấu hình Calibrated trùng lựa chọn trên validation 15 build chỉ ở gpt-oss-20b, ở ba mô hình còn lại validation chọn cấu hình khác.
- **Số liệu khớp; giả thuyết viết trước**: chỉ thực nghiệm ở Table XII (preregistration, commit `7e61564`). Khi viết P1 và P3 nhóm đã biết kết quả test của cấu hình tương tự (commit `4955dcf`, 35 giây sau), xem sai lệch 7 trong `docs/preregistration.md`.
- **Thăm dò**: (a) khớp, nhưng phân tích làm sau khi đã xem kết quả test; dùng để định hướng và nêu giới hạn, không dùng để chọn cấu hình.
- **Chưa thực hiện** (không có số liệu trong phần kết quả): GPT-4o trên cùng 450 build, embedding thứ hai, nhiều lần chạy, build một lỗi thật. Xem [Research/BLUEPRINT.md](../Research/BLUEPRINT.md).

## 2. Rà soát theo các điểm thầy nêu

| Điểm rà soát | Tình trạng trong công trình |
|---|---|
| Kích thước mẫu và đơn vị quan sát độc lập | 450 build test (150 mỗi nguồn), 11.304 failure. Đơn vị kiểm định là build, nhưng build **không độc lập**: nhiều build dùng chung lỗi gốc (Bears-43 có trong 55 build, Bears-217 trong 30 build). Vì vậy mọi kết luận chính kèm bootstrap theo cụm lỗi gốc (130 cụm theo lỗi gốc chiếm ưu thế), và kiểm định không thua kém dùng hoán vị theo cụm. |
| Tách dữ liệu phát triển, hiệu chỉnh, kiểm tra | Phát triển và chọn cấu hình chính: 15 build validation (không trùng build với test, nhưng trùng 14/29 lỗi gốc Bears). Thực nghiệm đăng ký trước: 78 build validation không trùng build và lỗi gốc nào với test. Test: 450 build, chỉ chạy với cấu hình đã cố định. Các phân tích làm sau khi xem test được ghi là thăm dò. |
| Nhãn tham chiếu (ground truth) | Nhãn lỗi gốc của MFCI-Bench (`ground_truth_bug`), do tác giả benchmark gán khi ghép lỗi; nhóm không gán nhãn. Giới hạn: build là tổ hợp tổng hợp nhiều lỗi thật, không phải build CI thật (Threats, Construct). |
| Dữ liệu thiếu, timeout, lỗi hạ tầng, trường hợp bị loại | Không loại build nào: cả 450 build test và 78 build validation có đủ đầu ra LLM cho mọi failure. Khi LLM trả về JSON không đọc được, hệ thống dùng giá trị dự phòng xác định (khẳng định 15); số lượng được báo cáo theo từng mô hình. Lượt chạy Kaggle dừng giữa chừng được nối tiếp bằng tệp `llm_parts_*.jsonl`, không chạy lại build đã xong. |
| Khoảng tin cậy, độ lớn hiệu ứng, số lần lấy mẫu lại, độ phân giải, đa so sánh | Bootstrap 10.000 lần theo build và theo cụm lỗi gốc; rank-biserial; Holm trong từng mô hình (12 phép kiểm ở RQ2–RQ3, 6 ở Table VIII, 4 mô hình ở kiểm định không thua kém). Độ phân giải của kiểm định hoán vị: p nhỏ nhất là 1/10.001 ≈ 10⁻⁴, nên p báo cáo không nhỏ hơn mức này. Wilcoxon không dùng cho kiểm định không thua kém vì 87–89% build có chênh lệch bằng 0 (xem tiểu luận mục 5.8.1). |
| Thống nhất số liệu giữa các phiên bản | Số liệu chính của tiểu luận v7 (bản cuối), bài báo, slide và README đều lấy từ các tệp kết quả ở trên. Bản pilot cũ được đổi tên thành `LUU-TRU_*` để không nhầm. `evidence_check.py` là bước kiểm tra cuối trước mỗi lần nộp. |

## 3. Kết quả theo từng trường hợp

| Nội dung | Tệp |
|---|---|
| ARI, NMI, BCubed, thời gian từng build × 7 cấu hình × 4 mô hình | `reproduction/results/kaggle/<tag>_per_build.csv` |
| 4 công cụ nền trên 450 build | `reproduction/results/full450_baselines.csv` |
| Lợi ích LLM, quyết định của cổng, cổng lý tưởng từng build | `reproduction/results/selective_analysis/per_build_<tag>.csv` |
| Thực nghiệm đăng ký trước | `reproduction/results/val_disjoint/val_disjoint_confirm.json` |
| Đầu ra LLM gốc (cache, chế độ Replay) | GitHub Release `repro-v1`, mã SHA-256 trong `reproduction/fetch_data.sh` |
| Nhật ký chạy LLM (số lượt gọi, token, thời gian) | trường `meta` và `build_timings` trong từng cache; xem [AI_USAGE.md](../AI_USAGE.md) mục 2 |
