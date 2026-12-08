from _paths import *  # noqa
import csv, json, numpy as np
from collections import Counter
from scipy.stats import wilcoxon
base = {}
for r in csv.DictReader(open(RES / 'full450_baselines.csv')):
    base.setdefault(r['method'], {})[r['build_id']] = float(r['ari'])
B = {b['build_id']: b for b in json.load(open(FULL465)) if b['split'] == 'test'}
dom = {bid: Counter(f.get('ground_truth_bug') or f.get('bug_id') for f in b['failures']).most_common(1)[0][0] for bid, b in B.items()}
ids = sorted(B)
rng = np.random.default_rng(42)
def stats(a, b):
    d = np.array([a[i] - b[i] for i in ids])
    nz = d[np.abs(d) > 1e-9]; p = wilcoxon(nz).pvalue
    ranks = np.argsort(np.argsort(np.abs(nz))) + 1
    rb = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
    bb = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    cl = {}
    for i, x in zip(ids, d): cl.setdefault(dom[i], []).append(x)
    keys = list(cl)
    bc = []
    for _ in range(10000):
        pick = rng.integers(0, len(keys), len(keys))
        v = np.concatenate([cl[keys[k]] for k in pick]); bc.append(v.mean())
    return d.mean(), p, rb, np.percentile(bb, [2.5, 97.5]), np.percentile(bc, [2.5, 97.5])
out = {}
for t, dname in [('qwen', 'Qwen2.5-Coder-7B-Instruct'), ('gptoss', 'gpt-oss-20b-GGUF'), ('deepseek', 'DeepSeek-Coder-V2-Lite-Instruct-GGUF'), ('qwen3coder', 'Qwen3-Coder-30B-A3B-Instruct-GGUF')]:
    R = {}
    for r in csv.DictReader(open(KAGGLE / f'{t}_per_build.csv')):
        R.setdefault(r['method'], {})[r['build_id']] = float(r['ari'])
    for m in ['HyTri+LLM (Calibrated)', 'HyTri-NoLLM', 'HyTri-Selective (Proposed)']:
        if m == 'HyTri-NoLLM' and t != 'qwen': continue
        s = stats(R[m], base['BuildSheriff'])
        print(t, m, 'd=%+.4f p=%.2e rb=%.2f build[%+.4f;%+.4f] cluster[%+.4f;%+.4f]' % (s[0], s[1], s[2], *s[3], *s[4]))
