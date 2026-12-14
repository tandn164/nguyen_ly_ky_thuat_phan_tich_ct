"""Việc 2.4: tạo tập validation mới KHÔNG trùng lỗi gốc với 450 build test, đúng docs/preregistration.md.
Seed 20261214; chia đều ba nguồn; mỗi nguồn lấy n = min(số build đủ điều kiện của nguồn ít nhất, 50).
Chạy từ gốc kho (sau fetch_data.sh): python reproduction/scripts/build_val_disjoint.py
Đầu ra: reproduction/data/val_disjoint_builds.json (định dạng giống full_465_builds.json, split='tuning2')
        reproduction/data/val_disjoint_selection.json (nhật ký chọn)"""
from _paths import *  # noqa
import json, gzip, io, random, hashlib, zstandard
import os
from export_pilot_45 import slim_build
SRC = {'defects4j': 'Defects4J-Real', 'bears': 'Bears-Real', 'bugswarm': 'BugSwarm-Real'}
SEED = 20261214
test_ids, test_causes = set(), {v: set() for v in SRC.values()}
for s, name in SRC.items():
    for l in gzip.open(MFCI / 'data' / 'eval' / f'{s}.jsonl.gz', 'rt'):
        b = json.loads(l); test_ids.add(b['build_id'])
        for f in b['failures']: test_causes[name].add(f['ground_truth_bug'])
old_val = set(json.load(open(FULL465)) and [b['build_id'] for b in json.load(open(FULL465)) if b['split'] != 'test'])
cand = {}
for s, name in SRC.items():
    cand[s] = []
    d = zstandard.ZstdDecompressor(max_window_size=2**31)
    with open(MFCI_FULL / f'{s}_synthetic_builds.jsonl.zst', 'rb') as fh:
        for line in io.TextIOWrapper(d.stream_reader(fh), encoding='utf-8'):
            if '"build_id"' not in line: continue
            b = json.loads(line)
            if b['build_id'] in test_ids: continue
            if {f['ground_truth_bug'] for f in b['failures']} & test_causes[name]: continue
            cand[s].append(b)
    cand[s].sort(key=lambda b: b['build_id'])
n = min(50, min(len(v) for v in cand.values()))
rng = random.Random(SEED)
out, log = [], {'seed': SEED, 'n_per_source': n, 'eligible': {s: len(v) for s, v in cand.items()}, 'chosen': {}}
for s, name in SRC.items():
    pick = rng.sample(cand[s], n)
    log['chosen'][s] = sorted(b['build_id'] for b in pick)
    log.setdefault('overlap_with_old_val15', {})[s] = sorted(set(log['chosen'][s]) & old_val)
    for b in sorted(pick, key=lambda b: b['build_id']):
        out.append(slim_build(b, name, 'tuning2'))
log['n_builds'] = len(out); log['n_failures'] = sum(len(b['failures']) for b in out)
log['causes'] = {name: len({f['ground_truth_bug'] for b in out if b['source'] == name for f in b['failures']}) for name in SRC.values()}
p = DATA / 'val_disjoint_builds.json'
json.dump(out, open(p, 'w'), ensure_ascii=False)
log['sha256'] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
json.dump(log, open(DATA / 'val_disjoint_selection.json', 'w'), indent=1)
json.dump(log, open(RES / 'val_disjoint_selection.json', 'w'), indent=1)  # bản commit được (data/ bị .gitignore)
print(json.dumps({k: v for k, v in log.items() if k != 'chosen'}, indent=1))
