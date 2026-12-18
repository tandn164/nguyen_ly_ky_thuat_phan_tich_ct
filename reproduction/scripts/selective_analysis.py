"""Nộp lần 3, yêu cầu riêng cho 06KH: (1) kiểm định không thua kém, (2) lợi ích LLM theo từng build,
(3) kiểm tra cơ chế quyết định gọi LLM so với cổng lý tưởng. Chỉ dùng cache LLM đã lưu (CPU).
Chạy từ gốc kho: python reproduction/scripts/selective_analysis.py
Đầu ra: reproduction/results/selective_analysis/{summary.json, per_build_<tag>.csv}"""
from _paths import *  # noqa
import json, csv, numpy as np
from collections import Counter, defaultdict
from scipy.stats import wilcoxon, spearmanr, rankdata
from sklearn.metrics import roc_auc_score
import run_rqs_clean as R

DELTA = 0.01          # biên không thua kém (đặt trong preregistration.md, P2)
B = 10000
GATE_T = 0.3
EPS = 1e-12
OUT = RES / 'selective_analysis'; OUT.mkdir(exist_ok=True)
TEST = [b for b in json.load(open(FULL465)) if b['split'] == 'test']
DOM = {b['build_id']: Counter(f['ground_truth_bug'] for f in b['failures']).most_common(1)[0][0] for b in TEST}
NOLLM = dict(weights=R.CODE_DEFAULT, use_sem=False, hyp_mode='none')
CAL = dict(weights=R.STATIC_BALANCED, use_sem=True, hyp_mode='llm', sem_cal='minmax', disagreement_penalty=0.1)
MMO = dict(weights=R.CODE_DEFAULT, use_sem=True, hyp_mode='llm', sem_cal='minmax', disagreement_penalty=0.2)
V2BR = {'qwen': ('Calibrated', CAL), 'gptoss': ('Calibrated', CAL), 'deepseek': ('Min-Max only', MMO), 'qwen3coder': ('Min-Max only', MMO)}
PRE = json.load(open(RES / 'val_disjoint' / 'val_disjoint_confirm.json'))['models']


def add_zsig(prep):
    for it in prep:
        cos = 2 * it['s_sem']['none'] - 1; n = cos.shape[0]
        if n > 1:
            mask = ~np.eye(n, dtype=bool); x = cos[mask]; m, sd = x.mean(), x.std()
            z = (cos - m) / sd if sd > 1e-9 else np.zeros_like(cos); v = 1 / (1 + np.exp(-z))
        else:
            v = np.ones_like(cos)
        np.fill_diagonal(v, 1.0); it['s_sem']['zsig'] = v
    return prep


def conf(it): return max(it['base_signals'].get_confidence('pdm'), it['base_signals'].get_confidence('overlap'))
def fshort(it): return float(np.mean([len(f.frames) <= 3 for f in it['failures']])) if it['failures'] else 0.0


def ni_test(d, ids, seed):
    """Không thua kém: H0 mean(d) <= -DELTA, H1 mean(d) > -DELTA (một phía, alpha 0,05).
    (a) cận dưới KTC một phía 95% bằng bootstrap theo build và theo cụm lỗi gốc;
    (b) Wilcoxon một phía trên d + DELTA; (c) hoán vị đổi dấu một phía trên d + DELTA, theo cụm lỗi gốc."""
    rng = np.random.default_rng(seed); n = len(d)
    bb = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    cl = defaultdict(list)
    for i, x in zip(ids, d): cl[DOM[i]].append(x)
    arr = [np.array(v) for v in cl.values()]; k = len(arr)
    bc = np.array([np.concatenate([arr[j] for j in rng.integers(0, k, k)]).mean() for _ in range(B)])
    s = d + DELTA; nz = s[np.abs(s) > EPS]
    pw = float(wilcoxon(nz, alternative='greater').pvalue) if len(nz) else 1.0
    sums = np.array([v.sum() + DELTA * len(v) for v in arr]); obs = sums.sum()
    perm = np.array([(sums * rng.choice([-1, 1], k)).sum() for _ in range(B)])
    pp = float((1 + (perm >= obs).sum()) / (B + 1))
    return dict(mean=float(d.mean()), lb_build=float(np.percentile(bb, 5)), lb_cluster=float(np.percentile(bc, 5)),
                ci90_cluster=[float(np.percentile(bc, 5)), float(np.percentile(bc, 95))],
                p_wilcoxon=pw, p_perm_cluster=pp, n_clusters=k,
                min_p_perm=float(1 / (B + 1)))


def holm(ps):
    o = np.argsort(ps); k = len(ps); out = [0.0] * k; run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (k - i) * ps[j])); out[j] = run
    return out


S = {}
for tag, _ in MODELS:
    prep = add_zsig(R.precompute_builds(TEST, json.load(open(CACHE / f'llm_cache_{tag}.json'))))
    ids = [it['build_id'] for it in prep]
    ev = lambda cfg: np.array([R.run_build(it, **cfg)[0]['ari'] for it in prep])
    w, lam, nm = PRE[tag]['val']['chosen']; gpre = PRE[tag]['val']['gate']
    PCFG = dict(weights=R.PROFILES[w], use_sem=True, hyp_mode='llm', sem_cal=nm, disagreement_penalty=lam)
    nol, v2b, pre = ev(NOLLM), ev(V2BR[tag][1]), ev(PCFG)
    c = np.array([conf(it) for it in prep]); sc = np.array([it['short_circuit'] for it in prep])
    src = np.array([it['source'] for it in prep]); nf = np.array([it['num_failures'] for it in prep])
    k = np.array([it['num_true_clusters'] for it in prep]); fs = np.array([fshort(it) for it in prep])
    call = (~sc) & (c < GATE_T); callp = (~sc) & (c < gpre)
    sel_v2 = np.where(call, v2b, nol); sel_pre = np.where(callp, pre, nol)
    res = {}
    # ---------- (1) không thua kém ----------
    res['ni'] = {'v2_vs_always_same_branch': ni_test(sel_v2 - v2b, ids, 11),
                 'prereg_vs_always_same_branch': ni_test(sel_pre - pre, ids, 12)}
    # ---------- (2) lợi ích theo từng build: always-call (nhánh v2) - NoLLM ----------
    g = v2b - nol
    res['benefit'] = dict(
        mean=float(g.mean()), helped=int((g > EPS).sum()), hurt=int((g < -EPS).sum()), tied=int((np.abs(g) <= EPS).sum()),
        by_source={s: dict(n=int((src == s).sum()), mean=float(g[src == s].mean()), helped=int((g[src == s] > EPS).sum()),
                           hurt=int((g[src == s] < -EPS).sum())) for s in ['Defects4J-Real', 'Bears-Real', 'BugSwarm-Real']},
        tied_short_circuit=int(sc.sum()),
        gain_sum=float(g[g > 0].sum()), loss_sum=float(-g[g < 0].sum()),
        top10_share_of_gain=float(np.sort(g[g > 0])[::-1][:10].sum() / g[g > 0].sum()) if (g > 0).any() else 0.0,
        spearman_conf=dict(zip(['rho', 'p'], map(float, spearmanr(c[~sc], g[~sc])))),
        spearman_short=dict(zip(['rho', 'p'], map(float, spearmanr(fs[~sc], g[~sc])))),
        spearman_nfail=dict(zip(['rho', 'p'], map(float, spearmanr(nf[~sc], g[~sc])))),
        by_conf_bin={f'[{a},{b})': dict(n=int(((c >= a) & (c < b) & ~sc).sum()),
                                         mean=float(g[(c >= a) & (c < b) & ~sc].mean()) if ((c >= a) & (c < b) & ~sc).any() else None,
                                         helped=int((g[(c >= a) & (c < b) & ~sc] > EPS).sum()), hurt=int((g[(c >= a) & (c < b) & ~sc] < -EPS).sum()))
                     for a, b in [(0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.01)]})
    # theo cụm lỗi gốc trong Bears
    bc = defaultdict(list)
    for i, x, s in zip(ids, g, src):
        if s == 'Bears-Real': bc[DOM[i]].append(x)
    res['benefit']['bears_by_root_cause'] = sorted([dict(cause=kk, n=len(v), mean=float(np.mean(v))) for kk, v in bc.items()], key=lambda r: -r['n'])[:6]
    # ---------- (3) cơ chế quyết định ----------
    oracle = (~sc) & (g > EPS)            # cổng lý tưởng: gọi đúng các build được lợi
    tp = int((call & oracle).sum()); fp = int((call & ~oracle).sum()); fn = int((~call & oracle).sum())
    sel_or = np.where(oracle, v2b, nol)
    eligible = ~sc
    auc = float(roc_auc_score(oracle[eligible], -c[eligible])) if 0 < oracle[eligible].sum() < eligible.sum() else None
    auc_b = None
    mb = eligible & (src == 'Bears-Real')
    if 0 < oracle[mb].sum() < mb.sum(): auc_b = float(roc_auc_score(oracle[mb], -c[mb]))
    # cổng xếp hạng theo conf với cùng tỷ lệ gọi; ngưỡng tốt nhất trên test (chỉ để tham chiếu, thăm dò)
    sweep = {}
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]:
        cl_ = eligible & (c < t); sweep[str(t)] = dict(call=float(cl_.mean()), ari=float(np.where(cl_, v2b, nol).mean()))
    res['gate'] = dict(call_rate=float(call.mean()), oracle_call_rate=float(oracle.mean()), tp=tp, fp=fp, fn=fn,
                       precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                       ari=dict(nollm=float(nol.mean()), always=float(v2b.mean()), selective=float(sel_v2.mean()), oracle=float(sel_or.mean())),
                       captured_gain=float((sel_v2 - nol).sum() / max((sel_or - nol).sum(), EPS)),
                       auc_conf_all=auc, auc_conf_within_bears=auc_b,
                       fn_by_source={s: int((~call & oracle & (src == s)).sum()) for s in ['Defects4J-Real', 'Bears-Real', 'BugSwarm-Real']},
                       fp_by_source={s: int((call & ~oracle & (src == s)).sum()) for s in ['Defects4J-Real', 'Bears-Real', 'BugSwarm-Real']},
                       conf_range_called=[float(c[call].min()), float(c[call].max())] if call.any() else None,
                       conf_min_not_called=float(c[eligible & ~call].min()),
                       sweep=sweep)
    S[tag] = res
    with open(OUT / f'per_build_{tag}.csv', 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['build_id', 'source', 'root_cause', 'num_failures', 'k', 'short_circuit', 'conf', 'frac_short_stack',
                                          'ari_nollm', 'ari_always_v2branch', 'ari_selective_v2', 'gain', 'gate_call', 'oracle_call'])
        for j, i in enumerate(ids):
            wr.writerow([i, src[j], DOM[i], nf[j], k[j], int(sc[j]), round(c[j], 4), round(fs[j], 4), round(nol[j], 6), round(v2b[j], 6),
                         round(sel_v2[j], 6), round(g[j], 6), int(call[j]), int(oracle[j])])
    ni = res['ni']['v2_vs_always_same_branch']; gg = res['gate']
    print(tag, 'NI v2: mean %+.4f LB(build) %+.4f LB(cluster) %+.4f p_w %.2g p_perm %.2g' % (ni['mean'], ni['lb_build'], ni['lb_cluster'], ni['p_wilcoxon'], ni['p_perm_cluster']), flush=True)
    print('   benefit helped/hurt/tied', res['benefit']['helped'], res['benefit']['hurt'], res['benefit']['tied'], 'by src', {s: (v['helped'], v['hurt'], round(v['mean'], 4)) for s, v in res['benefit']['by_source'].items()})
    print('   gate P %.2f R %.2f tp/fp/fn %d/%d/%d ari sel %.4f oracle %.4f captured %.2f AUC %.3f AUC_bears %s' % (gg['precision'], gg['recall'], tp, fp, fn, gg['ari']['selective'], gg['ari']['oracle'], gg['captured_gain'], auc, auc_b))
# Holm qua 4 mô hình cho từng họ
for fam in ['v2_vs_always_same_branch', 'prereg_vs_always_same_branch']:
    for key in ['p_wilcoxon', 'p_perm_cluster']:
        hp = holm([S[t]['ni'][fam][key] for t, _ in MODELS])
        for (t, _), h in zip(MODELS, hp): S[t]['ni'][fam][key + '_holm'] = h
json.dump(S, open(OUT / 'summary.json', 'w'), indent=1)
for t, _ in MODELS:
    for fam in ['v2_vs_always_same_branch', 'prereg_vs_always_same_branch']:
        n = S[t]['ni'][fam]
        print(t, fam[:6], 'mean %+.4f LB_b %+.4f LB_c %+.4f pW_holm %.3g pP_holm %.3g -> %s' % (
            n['mean'], n['lb_build'], n['lb_cluster'], n['p_wilcoxon_holm'], n['p_perm_cluster_holm'],
            'NON-INFERIOR' if n['lb_cluster'] > -DELTA and n['p_perm_cluster_holm'] < 0.05 else 'not shown'))
