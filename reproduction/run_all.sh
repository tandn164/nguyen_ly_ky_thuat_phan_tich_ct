#!/usr/bin/env bash
# Chạy lại toàn bộ phân tích bước 3b trên CPU. Chạy từ gốc kho: bash reproduction/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
S=reproduction/scripts
$PY $S/extract_val.py          # 15 build validation từ corpus đầy đủ
$PY $S/build_full465.py        # -> reproduction/data/full_465_builds.json (450 test + 15 validation)
for t in qwen gptoss deepseek qwen3coder; do
  $PY $S/verify_repro.py $t    # so từng build với kết quả Kaggle, kỳ vọng n_mismatch=0
done
$PY $S/run_baselines450.py     # TraceSim, PWOverlap, ReBucket, BuildSheriff trên 450 build
$PY $S/rerun_3b.py             # RQ1 vá lỗi, phân bố S_semantic, quét ngưỡng cổng, BugSwarm stack ngắn
$PY $S/bs_ci.py                # bootstrap theo build và theo cụm so với BuildSheriff
$PY $S/fig_sem.py && $PY $S/fig1.py
$PY $S/build_val_disjoint.py   # 78 build validation không trùng lỗi gốc (việc 2.4)
$PY $S/val_disjoint_confirm.py # thực nghiệm đăng ký trước, P1-P4 (Bảng 19)
# Phân tích thăm dò (tiểu luận mục 5.4, 5.6; bài báo Table VIII–XI)
$PY $S/selective_v2_same_branch.py   # Selective v2 so với luôn gọi cùng nhánh (Bảng 13b)
for t in qwen gptoss deepseek qwen3coder; do
  $PY $S/exploratory_norm_single.py $t norm     # so các cách chuẩn hóa (Bảng 17)
  $PY $S/exploratory_norm_single.py $t single   # build con một lỗi (Bảng 16)
done
$PY $S/exploratory_summary.py        # tổng hợp cho Bảng 16, 17
$PY $S/gate_short_stack.py           # cổng stack ngắn (Bảng 18)
# Nộp lần 3: cơ chế cổng, lợi ích theo build, không thua kém, độc lập validation (mục 5.8)
$PY $S/selective_analysis.py
$PY $S/val_independence.py
$PY $S/final_review_analysis.py   # góp ý 23/12: cổng trên 78 build, theo nguồn, lợi ích giữ lại
$PY bai-bao/figs.py                  # 3 hình của bài báo -> bai-bao/fig/
