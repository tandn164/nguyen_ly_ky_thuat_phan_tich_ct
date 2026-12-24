"""Bản cuối (góp ý ngày 23/12): bổ sung phân tích từ cache đã lưu (CPU).
(1) Cổng Selective v2 trên 78 build validation mới: NoLLM, luôn gọi, Selective, KTC theo cụm lỗi gốc.
(2) Cả 12 cấu hình của lưới so với NoLLM trên 78 build và trên test.
(3) RQ3 trên 78 build: không chuẩn hóa (Default) so với Min-Max only.
(4) Phần lợi ích giữ lại của Selective v2 trên test và kết luận không thua kém theo nguồn.
(5) Hai quy tắc kết luận không thua kém (chỉ cận dưới; cận dưới và p Holm) cho Table XIII.
Chạy từ gốc kho: python reproduction/scripts/final_review_analysis.py
Đầu ra: reproduction/results/final_review/summary.json"""
from _paths import *  # noqa
import json, itertools, numpy as np
from collections import Counter, defaultdict
import run_rqs_clean as R

B = 10000; DELTA = 0.01; GATE_T = 0.3
OUT = RES / 'final_review'; OUT.mkdir(exist_ok=True)
VAL = json.load(open(DATA / 'val_disjoint_builds.json'))
TEST = [b for b in json.load(open(FULL465)) if b['split'] == 'test']
DOM = {b['build_id']: Counter(f['ground_truth_bug'] for f in b['failures']).most_common(1)[0][0] for b in VAL + TEST}
SRC = {b['build_id']: b.get('source') or b['build_id'].split('_')[1] for b in VAL + TEST}
NOLLM = dict(weights=R.CODE_DEFAULT, use_sem=False, hyp_mode='none')
DEFAULT = dict(weights=R.CODE_DEFAULT, use_sem=True, hyp_mode='llm', sem_cal='none', disagreement_penalty=0.2)
CAL = dict(weights=R.STATIC_BALANCED, use_sem=True, hyp_mode='llm', sem_cal='minmax', disagreement_penalty=0.1)
MMO = dict(weights=R.CODE_DEFAULT, use_sem=True, hyp_mode='llm', sem_cal='minmax', disagreement_penalty=0.2)
V2BR = {'qwen': ('Calibrated', CAL), 'gptoss': ('Calibrated', CAL), 'deepseek': ('Min-Max only', MMO), 'qwen3coder': ('Min-Max only', MMO)}
WEIGHTS = ['code_default', 'paper_fixed_diff', 'static_balanced']
SA = json.load(open(RES / 'selective_analysis' / 'summary.json'))


def conf(it): return max(it['base_signals'].get_confidence('pdm'), it['base_signals'].get_confidence('overlap'))
def run(prep, cfg): return {it['build_id']: R.run_build(it, **cfg)[0]['ari'] for it in prep}


def clus_ci(ids, d, seed, two=True):
    rng = np.random.default_rng(seed); cl = defaultdict(list)
    for i, x in zip(ids, d): cl[DOM[i]].append(x)
    arr = [np.array(v) for v in cl.values()]; k = len(arr)
    bc = np.array([np.concatenate([arr[j] for j in rng.integers(0, k, k)]).mean() for _ in range(B)])
    return dict(mean=float(d.mean()), ci95=[float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
                lb95_one_sided=float(np.percentile(bc, 5)), n_clusters=k)


res = {}
for tag, _ in MODELS:
    vprep = R.precompute_builds(VAL, json.load(open(CACHE / f'llm_cache_{tag}_valdisjoint.json')))
    tprep = R.precompute_builds(TEST, json.load(open(CACHE / f'llm_cache_{tag}.json')))
    r = {}
    for split, prep in [('val78', vprep), ('test450', tprep)]:
        ids = [it['build_id'] for it in prep]; A = lambda d: np.array([d[i] for i in ids])
        nol = run(prep, NOLLM); alw = run(prep, V2BR[tag][1]); dfl = run(prep, DEFAULT); mmo = run(prep, MMO)
        call = {it['build_id']: (not it['short_circuit'] and conf(it) < GATE_T) for it in prep}
        sel = {i: (alw[i] if call[i] else nol[i]) for i in ids}
        n, a, s = A(nol), A(alw), A(sel)
        out = dict(n=len(ids), calls=int(sum(call.values())), nollm=float(n.mean()), always=float(a.mean()), selective=float(s.mean()),
                   default=float(A(dfl).mean()), minmax_only=float(A(mmo).mean()),
                   always_minus_nollm=clus_ci(ids, a - n, 1), selective_minus_always=clus_ci(ids, s - a, 2),
                   selective_minus_nollm=clus_ci(ids, s - n, 3), mmo_minus_default=clus_ci(ids, A(mmo) - A(dfl), 4),
                   mmo_vs_default_helped=int(np.sum(A(mmo) - A(dfl) > 1e-9)), mmo_vs_default_hurt=int(np.sum(A(mmo) - A(dfl) < -1e-9)))
        g = a - n
        out['helped_conf'] = sorted(round(conf(it), 3) for it in prep if g[ids.index(it['build_id'])] > 1e-9)
        if split == 'val78':
            ex = sorted(((g[k], ids[k]) for k in range(len(ids)) if not call[ids[k]]), reverse=True)[:3]
            out['top_missed'] = [dict(build=b, conf=round(conf(vprep[ids.index(b)]), 3), nollm=nol[b], always=alw[b]) for _, b in ex]
            # 12 cấu hình của lưới so với NoLLM
            grid = {}
            for w, lam, norm in itertools.product(WEIGHTS, [0.1, 0.2], ['minmax']):
                cfg = dict(weights=R.PROFILES[w], use_sem=True, hyp_mode='llm', sem_cal=norm, disagreement_penalty=lam)
                grid[f'{w}|{lam}|{norm}'] = float(A(run(prep, cfg)).mean())
            out['grid_minmax'] = grid
        else:
            out['retained_gain'] = float((s.mean() - n.mean()) / (a.mean() - n.mean()))
            bys = {}
            for src in sorted(set(SRC[i] for i in ids)):
                m = np.array([SRC[i] == src for i in ids])
                sub = [i for i in ids if SRC[i] == src]
                bys[src] = dict(nollm=float(n[m].mean()), always=float(a[m].mean()), selective=float(s[m].mean()),
                                sel_minus_always=clus_ci(sub, (s - a)[m], 5))
            out['by_source'] = bys
        r[split] = out
    ni = SA[tag]['ni']
    r['ni_rules'] = {fam: dict(lb_only=ni[fam]['lb_cluster'] > -DELTA,
                              lb_and_holm=ni[fam]['lb_cluster'] > -DELTA and ni[fam]['p_perm_cluster_holm'] < 0.05)
                     for fam in ni}
    # (6) độ nhạy theo biên: biên = một nửa lợi ích của LLM (luôn gọi − NoLLM trên test)
    half = (r['test450']['always'] - r['test450']['nollm']) / 2
    r['margin_sensitivity'] = dict(delta_over_gain=DELTA / (2 * half), half_gain_margin=half,
                                   pass_lb_half_margin=ni['v2_vs_always_same_branch']['lb_cluster'] > -half)
    res[tag] = r
    v, t = r['val78'], r['test450']
    print(tag, 'VAL78 calls', v['calls'], 'nollm %.4f always %.4f sel %.4f' % (v['nollm'], v['always'], v['selective']),
          'gain', [round(x, 4) for x in v['always_minus_nollm']['ci95']], '| default %.4f mmo %.4f h/h %d/%d' % (v['default'], v['minmax_only'], v['mmo_vs_default_helped'], v['mmo_vs_default_hurt']),
          '| TEST retained %.2f' % t['retained_gain'], {k: round(x['sel_minus_always']['mean'], 4) for k, x in t['by_source'].items()}, flush=True)
json.dump(res, open(OUT / 'summary.json', 'w'), indent=1)
