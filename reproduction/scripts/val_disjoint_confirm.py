"""Việc 2.4: thực nghiệm xác nhận theo docs/preregistration.md.
Bước 1 (chỉ validation mới, 78 build không trùng lỗi gốc với test): chọn trọng số × λ × chuẩn hóa, rồi ngưỡng cổng.
Bước 2 (test 450 build, chạy MỘT lần với cấu hình đã cố định): kiểm tra P1-P4.
Chạy từ gốc kho: python reproduction/scripts/val_disjoint_confirm.py
Cần: reproduction/cache/llm_cache_<tag>_valdisjoint.json (Kaggle, 78 build) và llm_cache_<tag>.json (465 build)."""
from _paths import *  # noqa
import json, itertools, numpy as np
from collections import Counter
from scipy.stats import wilcoxon, rankdata
import run_rqs_clean as R

VAL = json.load(open(DATA / 'val_disjoint_builds.json'))
TEST = [b for b in json.load(open(FULL465)) if b['split'] == 'test']
WEIGHTS = ['code_default', 'paper_fixed_diff', 'static_balanced']
LAMBDAS = [0.1, 0.2]
NORMS = ['minmax', 'zsig']
GATES = [0.2, 0.3, 0.4, 0.5]
NOLLM = dict(weights=R.CODE_DEFAULT, use_sem=False, hyp_mode='none')
EPS = 1e-12
OUT = RES / 'val_disjoint'; OUT.mkdir(exist_ok=True)


def add_zsig(prep):
    """z-score + sigmoid trên cos thô ngoài đường chéo (giống exploratory_norm_single.py)."""
    for it in prep:
        cos = 2 * it['s_sem']['none'] - 1; n = cos.shape[0]
        if n > 1:
            mask = ~np.eye(n, dtype=bool); x = cos[mask]; m, sd = x.mean(), x.std()
            z = (cos - m) / sd if sd > 1e-9 else np.zeros_like(cos)
            v = 1 / (1 + np.exp(-z))
        else:
            v = np.ones_like(cos)
        np.fill_diagonal(v, 1.0); it['s_sem']['zsig'] = v
    return prep


def cfg_of(w, lam, norm):
    return dict(weights=R.PROFILES[w], use_sem=True, hyp_mode='llm', sem_cal=norm, disagreement_penalty=lam)


def conf(it):
    return max(it['base_signals'].get_confidence('pdm'), it['base_signals'].get_confidence('overlap'))


def per_build(prep, cfg):
    return {it['build_id']: R.run_build(it, **cfg)[0]['ari'] for it in prep}


def selective(prep, call, nol, t):
    return {it['build_id']: (call[it['build_id']] if (not it['short_circuit'] and conf(it) < t) else nol[it['build_id']]) for it in prep}


def mean(d):
    return float(np.mean(list(d.values())))


def simplicity(key):
    """Hòa thì chọn đơn giản hơn: λ lớn hơn, Min-Max, rồi trọng số mặc định của mã."""
    w, lam, norm = key
    return (-lam, NORMS.index(norm), WEIGHTS.index(w))


def pick(scores, tie_key):
    best = max(scores.values())
    tied = [k for k, v in scores.items() if v >= best - EPS]
    return sorted(tied, key=tie_key)[0], tied


def rb(d):
    d = d[np.abs(d) > EPS]
    if not len(d): return 0.0
    r = rankdata(np.abs(d)); return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def wil(d):
    nz = d[np.abs(d) > EPS]
    return float(wilcoxon(nz).pvalue) if len(nz) else 1.0


DOM = {b['build_id']: Counter(f['ground_truth_bug'] for f in b['failures']).most_common(1)[0][0] for b in TEST}


def boot(ids, d, seed):
    rng = np.random.default_rng(seed)
    bb = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    cl = {}
    for i, x in zip(ids, d): cl.setdefault(DOM[i], []).append(x)
    keys = list(cl); arr = [np.array(cl[k]) for k in keys]
    bc = []
    for _ in range(10000):
        pk = rng.integers(0, len(keys), len(keys)); bc.append(np.concatenate([arr[k] for k in pk]).mean())
    return [float(x) for x in np.percentile(bb, [2.5, 97.5])], [float(x) for x in np.percentile(bc, [2.5, 97.5])]


def holm(ps):
    o = np.argsort(ps); k = len(ps); out = [0.0] * k; run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (k - i) * ps[j])); out[j] = run
    return out


RESULT = {}
for tag, _ in MODELS:
    # ---------------- Bước 1: chọn trên validation mới ----------------
    vprep = add_zsig(R.precompute_builds(VAL, json.load(open(CACHE / f'llm_cache_{tag}_valdisjoint.json'))))
    assert len(vprep) == 78, len(vprep)
    vnol = per_build(vprep, NOLLM)
    vgrid = {k: per_build(vprep, cfg_of(*k)) for k in itertools.product(WEIGHTS, LAMBDAS, NORMS)}
    vscore = {k: mean(v) for k, v in vgrid.items()}
    chosen, vtied = pick(vscore, simplicity)
    vgate = {t: mean(selective(vprep, vgrid[chosen], vnol, t)) for t in GATES}
    gate, gtied = pick(vgate, lambda t: (t != 0.3, t))
    vcalls = {t: sum(1 for it in vprep if not it['short_circuit'] and conf(it) < t) for t in GATES}

    # ---------------- Bước 2: test, chạy một lần ----------------
    tprep = add_zsig(R.precompute_builds(TEST, json.load(open(CACHE / f'llm_cache_{tag}.json'))))
    assert len(tprep) == 450
    ids = [it['build_id'] for it in tprep]
    tnol = per_build(tprep, NOLLM)
    tgrid = {k: per_build(tprep, cfg_of(*k)) for k in itertools.product(WEIGHTS, LAMBDAS, NORMS)}
    tsel = {t: selective(tprep, tgrid[chosen], tnol, t) for t in GATES}
    A = lambda d: np.array([d[i] for i in ids])
    always, sel, nol = A(tgrid[chosen]), A(tsel[gate]), A(tnol)
    tests = {}
    d1 = always - nol; ci_b, ci_c = boot(ids, d1, 1)
    tests['P1'] = dict(d=float(d1.mean()), p=wil(d1), rb=rb(d1), ci_build=ci_b, ci_cluster=ci_c)
    d2 = sel - always; ci_b, ci_c = boot(ids, d2, 2)
    tests['P2'] = dict(d=float(d2.mean()), p=wil(d2), rb=rb(d2), ci_build=ci_b, ci_cluster=ci_c,
                       call_rate=float(np.mean([not it['short_circuit'] and conf(it) < gate for it in tprep])))
    if chosen[2] == 'zsig':
        mm = A(tgrid[(chosen[0], chosen[1], 'minmax')]); d3 = always - mm; ci_b, ci_c = boot(ids, d3, 3)
        tests['P3'] = dict(d=float(d3.mean()), p=wil(d3), rb=rb(d3), ci_build=ci_b, ci_cluster=ci_c)
    hp = holm([tests[k]['p'] for k in tests])
    for k, h in zip(tests, hp): tests[k]['holm'] = h
    tscore = {k: mean(v) for k, v in tgrid.items()}
    tbest, ttied = pick(tscore, simplicity)
    tfull = {(k, t): mean(selective(tprep, tgrid[k], tnol, t)) for k in tgrid for t in GATES}
    tbest_full = max(tfull, key=lambda x: tfull[x])
    RESULT[tag] = dict(
        val=dict(n=len(vprep), nollm=mean(vnol), grid={'|'.join(map(str, k)): v for k, v in vscore.items()},
                 chosen=list(chosen), tied=[list(k) for k in vtied], gate_scores={str(t): v for t, v in vgate.items()},
                 gate_calls={str(t): c for t, c in vcalls.items()}, gate=gate, gate_tied=gtied),
        test=dict(nollm=mean(tnol), always=float(always.mean()), selective=float(sel.mean()),
                  grid={'|'.join(map(str, k)): v for k, v in tscore.items()},
                  selective_by_gate={str(t): mean(v) for t, v in tsel.items()},
                  best=list(tbest), best_tied=[list(k) for k in ttied],
                  best_full=[*tbest_full[0], tbest_full[1]], tests=tests,
                  rank_of_chosen=1 + sum(1 for v in tscore.values() if v > tscore[chosen] + EPS)))
    print(tag, 'VAL chosen', chosen, 'tied', len(vtied), 'gate', gate, {t: round(v, 4) for t, v in vgate.items()}, flush=True)
    print('   TEST nollm %.4f always %.4f sel %.4f' % (mean(tnol), always.mean(), sel.mean()), 'best', tbest, 'rank', RESULT[tag]['test']['rank_of_chosen'])
    for k, v in tests.items(): print('  ', k, {a: (round(b, 4) if isinstance(b, float) else [round(x, 4) for x in b]) for a, b in v.items()})

# ---------------- Kết luận P1-P4 theo điều kiện bác bỏ viết trước ----------------
M = [t for t, _ in MODELS]
p1_zero = sum(1 for t in M if RESULT[t]['test']['tests']['P1']['ci_cluster'][0] <= 0 <= RESULT[t]['test']['tests']['P1']['ci_cluster'][1])
p2_bad = [t for t in M if RESULT[t]['test']['tests']['P2']['d'] < -0.01 and RESULT[t]['test']['tests']['P2']['holm'] < 0.05]
p3_app = [t for t in M if 'P3' in RESULT[t]['test']['tests']]
p3_bad = [t for t in p3_app if RESULT[t]['test']['tests']['P3']['d'] < 0 and RESULT[t]['test']['tests']['P3']['holm'] < 0.05]
p4_cfg = sum(1 for t in M if RESULT[t]['val']['chosen'] == RESULT[t]['test']['best'])
p4_full = sum(1 for t in M if RESULT[t]['val']['chosen'] + [RESULT[t]['val']['gate']] == RESULT[t]['test']['best_full'])
VERD = dict(P1=dict(ci_contains_zero=p1_zero, rejected=p1_zero >= 3),
            P2=dict(failing_models=p2_bad, rejected=bool(p2_bad)),
            P3=dict(applicable=p3_app, minmax_better=p3_bad, rejected=len(p3_bad) >= 2 if p3_app else None),
            P4=dict(match_cfg=p4_cfg, match_cfg_and_gate=p4_full, met=p4_cfg >= 3))
print(json.dumps(VERD, indent=1))
json.dump(dict(models=RESULT, verdict=VERD), open(OUT / 'val_disjoint_confirm.json', 'w'), indent=1)
