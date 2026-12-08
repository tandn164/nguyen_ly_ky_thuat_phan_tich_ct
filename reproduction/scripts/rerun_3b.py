"""Bước 3b: các phân tích cần full_465_builds.json, cho 4 mô hình."""
from _paths import *  # noqa
import sys, json, csv, numpy as np, random
from collections import defaultdict
import run_rqs_clean as R
from scipy.stats import wilcoxon
MODELS = [('qwen', 'Qwen2.5-Coder-7B-Instruct'), ('gptoss', 'gpt-oss-20b-GGUF'),
          ('deepseek', 'DeepSeek-Coder-V2-Lite-Instruct-GGUF'), ('qwen3coder', 'Qwen3-Coder-30B-A3B-Instruct-GGUF')]
builds = json.load(open(FULL465))
SRCS = ['Defects4J-Real', 'Bears-Real', 'BugSwarm-Real']
OUT = {}
NOLLM = dict(weights=R.CODE_DEFAULT, use_sem=False, hyp_mode='none')
CFG = {
 'NoLLM': NOLLM,
 'Default': dict(weights=R.CODE_DEFAULT, use_sem=True, hyp_mode='llm'),
 'Unpatched_callopenai': dict(weights=R.CODE_DEFAULT, use_sem=True, hyp_mode='fallback'),
 'Default_bothpatched': dict(weights=R.PAPER_FIXED_DIFF, use_sem=True, hyp_mode='llm'),
 'Unpatched_both_nollm_diff018': dict(weights=R.PAPER_FIXED_DIFF, use_sem=False, hyp_mode='none'),
 'Calibrated': dict(weights=R.STATIC_BALANCED, use_sem=True, hyp_mode='llm', sem_cal='minmax', disagreement_penalty=0.1),
 'MinMaxOnly': dict(weights=R.CODE_DEFAULT, use_sem=True, hyp_mode='llm', sem_cal='minmax'),
}
def ev(items, cfg):
    return {it['build_id']: R.run_build(it, **cfg)[0]['ari'] for it in items}
def mean(d, items, src=None):
    v = [d[it['build_id']] for it in items if src is None or it['source'] == src]
    return float(np.mean(v))
def wil(a, b, ids):
    x = np.array([a[i] for i in ids]); y = np.array([b[i] for i in ids]); d = x - y
    nz = d[np.abs(d) > 1e-9]
    p = wilcoxon(nz).pvalue if len(nz) else 1.0
    return float(d.mean()), int((d > 1e-9).sum()), int((np.abs(d) <= 1e-9).sum()), int((d < -1e-9).sum()), float(p)

for tag, d in MODELS:
    cache = json.load(open(CACHE / f'llm_cache_{tag}.json'))
    prep = R.precompute_builds(builds, cache)
    test = [x for x in prep if x['split'] == 'test']; val = [x for x in prep if x['split'] != 'test']
    res = {k: ev(test, c) for k, c in CFG.items()}
    o = {'overall': {k: mean(v, test) for k, v in res.items()},
         'by_src': {k: {s: mean(v, test, s) for s in SRCS} for k, v in res.items()}}
    ids = [it['build_id'] for it in test]
    o['wil'] = {'Default_vs_Unpatched': wil(res['Default'], res['Unpatched_callopenai'], ids),
                'Unpatched_vs_NoLLM': wil(res['Unpatched_callopenai'], res['NoLLM'], ids),
                'Bothpatched_vs_Default': wil(res['Default_bothpatched'], res['Default'], ids)}
    # --- S_semantic distribution (same vs different root cause), before & after Min-Max
    dist = {}
    for s in SRCS:
        acc = {'cos_same': [], 'cos_diff': [], 'sem_same': [], 'sem_diff': [], 'mm_same': [], 'mm_diff': []}
        for it in test:
            if it['source'] != s: continue
            g = np.array(it['gt']); n = len(g)
            if n < 2: continue
            iu = np.triu_indices(n, 1); same = (g[:, None] == g[None, :])[iu]
            sem = it['s_sem']['none'][iu]; mm = it['s_sem']['minmax'][iu]; cos = 2 * sem - 1
            acc['cos_same'] += list(cos[same]); acc['cos_diff'] += list(cos[~same])
            acc['sem_same'] += list(sem[same]); acc['sem_diff'] += list(sem[~same])
            acc['mm_same'] += list(mm[same]); acc['mm_diff'] += list(mm[~same])
        allsem = np.array(acc['sem_same'] + acc['sem_diff'])
        dist[s] = {'cos_mean_all': float(np.mean(acc['cos_same'] + acc['cos_diff'])),
                   'cos_same': float(np.mean(acc['cos_same'])), 'cos_diff': float(np.mean(acc['cos_diff'])),
                   'frac_sem_ge_080': float((allsem >= 0.8).mean()),
                   'frac_cos_gt_080': float((2 * allsem - 1 > 0.8).mean()),
                   'mm_same': float(np.mean(acc['mm_same'])), 'mm_diff': float(np.mean(acc['mm_diff'])),
                   'gap_raw': float(np.mean(acc['sem_same']) - np.mean(acc['sem_diff'])),
                   'gap_mm': float(np.mean(acc['mm_same']) - np.mean(acc['mm_diff'])),
                   'n_pairs': len(allsem)}
        if tag == 'qwen':
            np.savez(RES / f'dist_{s}.npz', **{k: np.array(v) for k, v in acc.items()})
    o['dist'] = dist
    # --- gate threshold sweep (Selective v2: skip branch = NoLLM config; call branch = Calibrated or MinMaxOnly)
    def conf(it): return max(it['base_signals'].get_confidence('pdm'), it['base_signals'].get_confidence('overlap'))
    sweep = {}
    for split_name, items in [('val', val), ('test', test)]:
        nol = ev(items, NOLLM); cal = ev(items, CFG['Calibrated']); mmo = ev(items, CFG['MinMaxOnly'])
        for th in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.01]:
            call = [it for it in items if conf(it) < th and not it['short_circuit']]
            cids = {it['build_id'] for it in call}
            for br, B in [('Cal', cal), ('MM', mmo)]:
                a = np.mean([B[it['build_id']] if it['build_id'] in cids else nol[it['build_id']] for it in items])
                sweep[(split_name, th, br)] = (float(a), len(call) / len(items),
                                               {s: sum(1 for it in call if it['source'] == s) for s in SRCS})
    o['sweep'] = {f'{k[0]}|{k[1]}|{k[2]}': v for k, v in sweep.items()}
    # --- BugSwarm short-stack builds
    def depth(f): return len(f.frames)
    bs = [it for it in test if it['source'] == 'BugSwarm-Real']
    short = [it for it in bs if np.mean([depth(f) <= 2 for f in it['failures']]) >= 0.5]
    anys = [it for it in bs if any(depth(f) <= 2 for f in it['failures'])]
    o['bugswarm_short'] = {'n_build_majority_short': len(short), 'n_build_any_short': len(anys),
        'frac_fail_short': float(np.mean([depth(f) <= 2 for it in bs for f in it['failures']])),
        'majority': {k: (float(np.mean([res[k][it['build_id']] for it in short])) if short else None) for k in ['NoLLM', 'Default', 'Calibrated', 'MinMaxOnly']},
        'conf_majority': [round(conf(it), 3) for it in short]}
    # depth stats per source
    o['depth'] = {s: {'median': float(np.median([depth(f) for it in test if it['source'] == s for f in it['failures']])),
                      'frac_le2': float(np.mean([depth(f) <= 2 for it in test if it['source'] == s for f in it['failures']]))} for s in SRCS}
    OUT[tag] = o
    print(tag, json.dumps({'overall': o['overall'], 'wil': o['wil']}, indent=0))
json.dump(OUT, open(RES / 'buoc3b.json', 'w'), indent=1)
