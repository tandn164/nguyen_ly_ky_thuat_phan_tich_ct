"""Việc 2.6 (đánh giá lần 2): cổng Selective v3 = cổng v2 HOẶC tỷ lệ failure có stack ngắn (<= 3 frame) >= t.
t chọn trên 15 build validation; báo cáo trên 450 build test. Chạy từ gốc kho:
python reproduction/scripts/gate_short_stack.py"""
from _paths import *  # noqa
import json, numpy as np, pandas as pd
import run_rqs_clean as R
from scipy.stats import wilcoxon
builds = json.load(open(FULL465))
NOLLM = dict(weights=R.CODE_DEFAULT, use_sem=False, hyp_mode='none')
CAL = dict(weights=R.STATIC_BALANCED, use_sem=True, hyp_mode='llm', sem_cal='minmax', disagreement_penalty=0.1)
MMO = dict(weights=R.CODE_DEFAULT, use_sem=True, hyp_mode='llm', sem_cal='minmax')
BR = {'qwen': ('Cal', CAL, 'HyTri+LLM (Calibrated)'), 'gptoss': ('Cal', CAL, 'HyTri+LLM (Calibrated)'),
      'deepseek': ('MM', MMO, 'Ablation: Default + Min-Max only'), 'qwen3coder': ('MM', MMO, 'Ablation: Default + Min-Max only')}
TS = [0.3, 0.5, 0.7, 0.9]
def conf(it): return max(it['base_signals'].get_confidence('pdm'), it['base_signals'].get_confidence('overlap'))
def fshort(it): return float(np.mean([len(f.frames) <= 3 for f in it['failures']])) if it['failures'] else 0.0
def ev(items, cfg): return {it['build_id']: R.run_build(it, **cfg)[0]['ari'] for it in items}
OUT = {}
for tag, (bn, bcfg, bcol) in BR.items():
    prep = R.precompute_builds(builds, json.load(open(CACHE / f'llm_cache_{tag}.json')))
    res = {}
    for split in ['val', 'test']:
        items = [x for x in prep if (x['split'] == 'test') == (split == 'test')]
        nol = ev(items, NOLLM); br = ev(items, bcfg)
        def run(t, items=items, nol=nol, br=br):
            call = {it['build_id'] for it in items if not it['short_circuit'] and (conf(it) < 0.3 or (t is not None and fshort(it) >= t))}
            per = {i: (br[i] if i in call else nol[i]) for i in nol}
            return per, call
        res[split] = {'items': items, 'nol': nol, 'br': br, 'run': run}
    val = res['val']; vscore = {None: np.mean(list(val['run'](None)[0].values()))}
    for t in TS: vscore[t] = np.mean(list(val['run'](t)[0].values()))
    vcalls = {t: len(val['run'](t)[1]) for t in [None] + TS}
    best = max(TS, key=lambda t: vscore[t]); chosen = best if vscore[best] > vscore[None] + 1e-12 else None
    te = res['test']; items = te['items']; ids = [it['build_id'] for it in items]
    lat = pd.read_csv(KAGGLE / f'{tag}_per_build.csv').pivot(index='build_id', columns='method', values='latency_sec')
    bs13 = [it['build_id'] for it in items if it['source'] == 'BugSwarm-Real' and fshort(it) >= 0.5]
    rows = {}
    for t in [None] + TS:
        per, call = te['run'](t)
        L = np.mean([lat.loc[i, bcol] if i in call else lat.loc[i, 'HyTri-NoLLM'] for i in ids])
        rows['v2' if t is None else f't={t}'] = dict(ari=float(np.mean([per[i] for i in ids])), calls=len(call) / len(ids),
            call_src={s: sum(1 for it in items if it['build_id'] in call and it['source'] == s) for s in ['Defects4J-Real', 'Bears-Real', 'BugSwarm-Real']},
            bugswarm=float(np.mean([per[it['build_id']] for it in items if it['source'] == 'BugSwarm-Real'])),
            bs13=float(np.mean([per[i] for i in bs13])), latency=float(L), per=per)
    always = float(np.mean([te['br'][i] for i in ids]))
    v2 = rows['v2']['per']; stats = {}
    for k in [f't={t}' for t in TS]:
        a = np.array([rows[k]['per'][i] for i in ids]); b = np.array([v2[i] for i in ids]); d = a - b
        nz = d[np.abs(d) > 1e-9]
        stats[k] = dict(d=float(d.mean()), w=int((d > 1e-9).sum()), l=int((d < -1e-9).sum()), p=float(wilcoxon(nz).pvalue) if len(nz) else 1.0)
    for r in rows.values(): r.pop('per')
    OUT[tag] = dict(branch=bn, val_scores={str(k): float(v) for k, v in vscore.items()}, val_calls={str(k): v for k, v in vcalls.items()},
                    chosen=chosen, n_bs13=len(bs13), test=rows, always_same_branch=always, vs_v2=stats)
    print(tag, bn, 'val', {str(k): round(v, 4) for k, v in vscore.items()}, 'val_calls', vcalls, 'chosen', chosen)
    for k, r in rows.items(): print('  ', k, round(r['ari'], 4), f"calls {r['calls']:.1%}", r['call_src'], 'BS', round(r['bugswarm'], 4), 'bs13', round(r['bs13'], 4), 'lat', round(r['latency'], 2), stats.get(k, ''))
    print('   always', round(always, 4))
(RES / 'exploratory').mkdir(exist_ok=True)
json.dump(OUT, open(RES / 'exploratory' / 'gate_short_stack.json', 'w'), indent=1)
