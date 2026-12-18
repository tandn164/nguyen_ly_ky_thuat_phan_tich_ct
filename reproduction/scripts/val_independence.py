"""Nộp lần 3: tính độc lập và tính đại diện của các tập validation (15 build cũ, 78 build mới) so với 450 build test.
Chạy từ gốc kho: python reproduction/scripts/val_independence.py
Đầu ra: reproduction/results/selective_analysis/val_independence.json"""
from _paths import *  # noqa
import json, numpy as np
from scipy.stats import mannwhitneyu
import run_rqs_clean as R

ALL = json.load(open(FULL465))
SETS = {'test450': [b for b in ALL if b['split'] == 'test'], 'val15': [b for b in ALL if b['split'] != 'test'],
        'val78': json.load(open(DATA / 'val_disjoint_builds.json'))}
CACHE_Q = json.load(open(CACHE / 'llm_cache_qwen.json')); CACHE_V = json.load(open(CACHE / 'llm_cache_qwen_valdisjoint.json'))
SRC = ['Defects4J-Real', 'Bears-Real', 'BugSwarm-Real']
OUT = RES / 'selective_analysis'; OUT.mkdir(exist_ok=True)
causes = {k: {s: {f['ground_truth_bug'] for b in v if b['source'] == s for f in b['failures']} for s in SRC} for k, v in SETS.items()}
ids = {k: {b['build_id'] for b in v} for k, v in SETS.items()}
res = {'build_overlap': {f'{a}&{b}': len(ids[a] & ids[b]) for a, b in [('test450', 'val15'), ('test450', 'val78'), ('val15', 'val78')]},
       'root_cause_overlap': {f'{a}&{b}': {s: [len(causes[a][s] & causes[b][s]), len(causes[a][s])] for s in SRC}
                              for a, b in [('test450', 'val15'), ('test450', 'val78')]},
       'features': {}}
for name, builds in SETS.items():
    prep = R.precompute_builds(builds, CACHE_V if name == 'val78' else CACHE_Q)
    f = {}
    for s in SRC:
        it = [x for x in prep if x['source'] == s]
        c = [max(x['base_signals'].get_confidence('pdm'), x['base_signals'].get_confidence('overlap')) for x in it]
        f[s] = dict(n=len(it), conf=c, nf=[x['num_failures'] for x in it], k=[x['num_true_clusters'] for x in it],
                    sc=int(sum(x['short_circuit'] for x in it)), gate_calls=int(sum((not x['short_circuit']) and cc < 0.3 for x, cc in zip(it, c))))
    res['features'][name] = f
summ = {}
for name, f in res['features'].items():
    summ[name] = {s: dict(n=v['n'], conf_median=float(np.median(v['conf'])), conf_lt_0_3=int(sum(c < 0.3 for c in v['conf'])),
                          failures_median=float(np.median(v['nf'])), k_mean=float(np.mean(v['k'])), short_circuit=v['sc'], gate_calls=v['gate_calls'])
                  for s, v in f.items()}
res['summary'] = summ
res['mwu_conf_val78_vs_test'] = {s: float(mannwhitneyu(res['features']['val78'][s]['conf'], res['features']['test450'][s]['conf']).pvalue) for s in SRC}
for f in res['features'].values():
    for v in f.values(): v.pop('conf'); v.pop('nf'); v.pop('k')
json.dump(res, open(OUT / 'val_independence.json', 'w'), indent=1)
print(json.dumps({k: res[k] for k in ['build_overlap', 'root_cause_overlap', 'summary', 'mwu_conf_val78_vs_test']}, indent=1))
