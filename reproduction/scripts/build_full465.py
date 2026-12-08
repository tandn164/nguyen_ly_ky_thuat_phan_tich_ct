"""Tạo data/full_465_builds.json: 450 build test (data/eval của MFCI-Bench) + 15 build validation (từ corpus đầy đủ)."""
from _paths import *  # noqa
import json, gzip, sys
import importlib.util, os
if os.environ.get('SLIM', 'pilot') == 'pilot':  # bản slim khớp lượt chạy Kaggle (0 build lệch)
    from export_pilot_45 import slim_build
else:
    from export_dataset_split import slim_build
SRC = {'defects4j': 'Defects4J-Real', 'bears': 'Bears-Real', 'bugswarm': 'BugSwarm-Real'}
out = []
for s, name in SRC.items():
    for l in gzip.open(MFCI / 'data' / 'eval' / f'{s}.jsonl.gz', 'rt'):
        out.append(slim_build(json.loads(l), name, 'test'))
val = json.load(open(DATA / 'val15_raw.json'))
for bid, b in sorted(val.items()):
    s = bid.split('_')[1]
    out.append(slim_build(b, SRC[s], 'tuning'))
json.dump(out, open(FULL465, 'w'), ensure_ascii=False)
print(len(out), sum(len(b['failures']) for b in out))
