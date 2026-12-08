"""Đường dẫn dùng chung. Mọi script đều chạy từ gốc kho: python reproduction/scripts/<tên>.py"""
import os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
REPRO = REPO / 'reproduction'
DATA = REPRO / 'data'                      # full_465_builds.json, val15_raw.json (tự sinh)
RES = REPRO / 'results'                    # kết quả và hình
KAGGLE = RES / 'kaggle'                    # <tag>_per_build.csv từ lượt chạy Kaggle của nhóm
CACHE = REPRO / 'cache'                    # llm_cache_<tag>.json (tải từ GitHub Release)
MFCI = Path(os.environ.get('MFCI_DIR', REPRO / 'external' / 'mfci-bench'))   # git clone MFCI-Bench
MFCI_FULL = Path(os.environ.get('MFCI_FULL', REPRO / 'external' / 'full'))   # *_synthetic_builds.jsonl.zst (release v1.0.0)
for p in (REPO, REPO / 'scripts'):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
for d in (DATA, RES, KAGGLE, CACHE): d.mkdir(parents=True, exist_ok=True)
FULL465 = DATA / 'full_465_builds.json'
MODELS = [('qwen', 'Qwen2.5-Coder-7B-Instruct'), ('gptoss', 'gpt-oss-20b-GGUF'),
          ('deepseek', 'DeepSeek-Coder-V2-Lite-Instruct-GGUF'), ('qwen3coder', 'Qwen3-Coder-30B-A3B-Instruct-GGUF')]
