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
