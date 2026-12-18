"""Tổng hợp đầu ra của exploratory_norm_single.py thành hai tệp dùng cho Bảng 16 và Bảng 17 của tiểu luận
(Table X, XI của bài báo). Chạy từ gốc kho sau exploratory_norm_single.py:
python reproduction/scripts/exploratory_summary.py
Đầu ra: reproduction/results/exploratory/{norm_stats.json, single_summary.json}"""
from _paths import *  # noqa
import json, numpy as np
from scipy.stats import wilcoxon

D = RES / 'exploratory'
TAGS = [t for t, _ in MODELS]
ALT = ['zsig', 'tanh', 'rank', 'abtt']


def holm(ps):
    o = np.argsort(ps); k = len(ps); out = [0.0] * k; run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (k - i) * ps[j])); out[j] = run
    return out


NS = {}
for t in TAGS:
    r = json.load(open(D / f'norm_{t}.json')); mm = np.array(r['minmax']['per'])
    out = {'none': {'ari': r['none']['ari']}, 'minmax': {'ari': r['minmax']['ari']}}
    ps = []
    for k in ALT:
        a = np.array(r[k]['per']); d = a - mm
        p = float(wilcoxon(a, mm).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
        out[k] = dict(ari=r[k]['ari'], d=float(d.mean()), p=p,
                      wtl=[int((d > 1e-12).sum()), int((np.abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())])
        ps.append(p)
    for k, h in zip(ALT, holm(ps)): out[k]['holm'] = h
    NS[t] = out
json.dump(NS, open(D / 'norm_stats.json', 'w'), indent=1)

SS = {}
for t in TAGS:
    r = json.load(open(D / f'single_{t}.json')); out = {}
    for name, rows in r.items():
        multi = [o for o in rows if o['n'] > 1]; open_ = [o for o in multi if not o['sc']]
        out[name] = [float(np.mean([o['k'] == 1 for o in multi])), float(np.mean([o['k'] == 1 for o in open_])),
                     float(np.mean([o['k'] for o in open_]))]
        out[name + '_src'] = {s: [round(float(np.mean([o['k'] == 1 for o in open_ if o['src'] == s])), 3),
                                  sum(1 for o in open_ if o['src'] == s)] for s in ['Defects4J-Real', 'Bears-Real', 'BugSwarm-Real']}
    SS[t] = out
json.dump(SS, open(D / 'single_summary.json', 'w'), indent=1)
print('norm', {t: {k: round(v['ari'], 4) for k, v in NS[t].items()} for t in TAGS})
print('single', {t: [round(x, 4) for x in SS[t]['MinMaxOnly']] for t in TAGS})
