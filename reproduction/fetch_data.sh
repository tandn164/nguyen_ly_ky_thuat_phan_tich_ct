#!/usr/bin/env bash
# Tải dữ liệu công khai cần cho gói tái lập. Chạy từ gốc kho: bash reproduction/fetch_data.sh
set -euo pipefail
cd "$(dirname "$0")"
MFCI_COMMIT=9dced3597dfecd64b992c68791bb3b695e442eb7
REL=https://github.com/LiorBroideBGU/MFCI-Bench/releases/download/v1.0.0
# Kho của nhóm, dùng để tải cache LLM từ GitHub Release (sửa nếu đổi tên kho):
OUR_REL=${OUR_REL:-https://github.com/tandn164/nguyen_ly_ky_thuat_phan_tich_ct/releases/download/repro-v1}

mkdir -p external/full cache
# 1) 450 build test: thư mục data/eval của MFCI-Bench
if [ ! -d external/mfci-bench ]; then
  git clone https://github.com/LiorBroideBGU/MFCI-Bench external/mfci-bench
  git -C external/mfci-bench checkout -q "$MFCI_COMMIT"
fi
# 2) Corpus đầy đủ (chỉ để lấy 15 build validation), khoảng 6 MB
for s in defects4j bears bugswarm; do
  f=external/full/${s}_synthetic_builds.jsonl.zst
  [ -f "$f" ] || curl -fL -o "$f" "$REL/${s}_synthetic_builds.jsonl.zst"
done
( cd external/full && sha256sum -c - <<'SUMS'
ac5cef310fa9d104ce777290ee5cf45e9622bee58b0ff1a2fddde5c5f228e300  defects4j_synthetic_builds.jsonl.zst
07e63739662c0c112d30d9f6e8c16da8a8fbcd2800877dd35d14948eaea19b51  bears_synthetic_builds.jsonl.zst
23dd0367f33a8004e5637632cbccb1fd6e73fea6de1cde58613f35b9c7a7651b  bugswarm_synthetic_builds.jsonl.zst
SUMS
)
# 3) Cache đầu ra LLM của 4 mô hình (sinh trên Kaggle), khoảng 77 MB nén
for t in qwen gptoss deepseek qwen3coder; do
  [ -f cache/llm_cache_$t.json ] && continue
  curl -fL "$OUR_REL/llm_cache_$t.json.gz" | gunzip > cache/llm_cache_$t.json
done
echo "Xong. Tiếp theo: bash reproduction/run_all.sh"
