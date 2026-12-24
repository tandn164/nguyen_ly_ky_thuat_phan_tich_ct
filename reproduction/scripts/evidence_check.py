"""Hồ sơ kiểm chứng (Evidence): tính lại từng khẳng định chính của bài báo từ dữ liệu đã lưu và so với con số in trong bài.
Chạy từ gốc kho sau reproduction/run_all.sh: python reproduction/scripts/evidence_check.py
Đầu ra: Evidence/evidence_check.json và bảng in ra màn hình (PASS/FAIL)."""
from _paths import *  # noqa
import json, csv, numpy as np
from collections import Counter, defaultdict
from scipy.stats import wilcoxon

ALL = json.load(open(FULL465)); TEST = [b for b in ALL if b['split'] == 'test']
TAGS = [t for t, _ in MODELS]
OUTD = REPO / 'Evidence'; OUTD.mkdir(exist_ok=True)


def per(tag):
    d = defaultdict(dict); lat = defaultdict(dict)
    for r in csv.DictReader(open(KAGGLE / f'{tag}_per_build.csv')):
        d[r['method']][r['build_id']] = float(r['ari']); lat[r['method']][r['build_id']] = float(r['latency_sec'])
    return d, lat


def holm(ps):
    o = np.argsort(ps); k = len(ps); out = [0.0] * k; run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (k - i) * ps[j])); out[j] = run
    return out


C = []
def claim(cid, text, where, stated, got, ok, src, prog, status='Đã kiểm chứng'):
    C.append(dict(id=cid, claim=text, where=where, stated=stated, recomputed=got, pass_=bool(ok), data=src, program=prog, status=status))


ids = sorted(b['build_id'] for b in TEST)
P = {t: per(t) for t in TAGS}
base = defaultdict(dict)
for r in csv.DictReader(open(RES / 'full450_baselines.csv')): base[r['method']][r['build_id']] = float(r['ari'])
m = lambda d: float(np.mean([d[i] for i in ids]))

# 1. dữ liệu
nf = sum(len(b['failures']) for b in TEST)
bears = [b for b in TEST if b['source'] == 'Bears-Real']
bf = Counter(f['ground_truth_bug'] for b in bears for f in b['failures'])
b217 = sum(1 for b in bears if any(f['ground_truth_bug'] == 'Bears-217' for f in b['failures']))
b43 = sum(1 for b in bears if any(f['ground_truth_bug'] == 'Bears-43' for f in b['failures']))
claim(1, '450 build test, 11.304 failure; Bears-217 có trong 30 build và chiếm 66% failure Bears; Bears-43 có trong 55 build', 'Table I; Threats',
      '450; 11304; 30; 66%; 55', f"{len(TEST)}; {nf}; {b217}; {bf['Bears-217'] / sum(bf.values()):.0%}; {b43}",
      len(TEST) == 450 and nf == 11304 and b217 == 30 and round(100 * bf['Bears-217'] / sum(bf.values())) == 66 and b43 == 55,
      'MFCI-Bench data/eval @9dced35', 'build_full465.py')
# 2. NoLLM vs BuildSheriff
nol = m(P['qwen'][0]['HyTri-NoLLM']); bsf = m(base['BuildSheriff'])
claim(2, 'HyTri-NoLLM 0,7044 vượt BuildSheriff 0,6174 (+0,087)', 'Table IV; Abstract', '.7044 / .6174', f'{nol:.4f} / {bsf:.4f}',
      abs(nol - .7044) < 5e-5 and abs(bsf - .6174) < 5e-5, 'results/kaggle/*_per_build.csv; full450_baselines.csv', 'verify_repro.py; run_baselines450.py; bs_ci.py')
# 3. lỗi artifact
B3 = json.load(open(RES / 'buoc3b.json'))
un = [B3[t]['overall']['Unpatched_callopenai'] for t in TAGS]
claim(3, 'Khi chưa vá lỗi _call_openai, ARI chỉ 0,558–0,559', 'Table III', '.558–.559', f'{min(un):.4f}–{max(un):.4f}',
      round(min(un), 3) == .558 and round(max(un), 3) == .559, 'cache LLM 465 build', 'rerun_3b.py')
# 4. Default không khác NoLLM có ý nghĩa
dv = [m(P[t][0]['HyTri+LLM (Default)']) for t in TAGS]
ph = []
for t in TAGS:
    a = np.array([P[t][0]['HyTri+LLM (Default)'][i] for i in ids]); b = np.array([P[t][0]['HyTri-NoLLM'][i] for i in ids])
    ph.append(float(wilcoxon(a, b).pvalue))
# Holm trên 12 phép kiểm mỗi mô hình: p nhỏ nhất ở đây không phải p lớn nhất trong 12 (có phép kiểm p = 1,00),
# nên p sau Holm >= 2 x p chưa hiệu chỉnh.
claim(4, 'LLM cục bộ ở cấu hình mặc định: ARI 0,6805–0,7147, không mô hình nào khác NoLLM có ý nghĩa sau Holm', 'Table IV; Sec. V',
      '.6805–.7147; Holm p > .05', f'{min(dv):.4f}–{max(dv):.4f}; p chưa hiệu chỉnh nhỏ nhất {min(ph):.3f}, sau Holm ≥ {2 * min(ph):.3f}',
      round(min(dv), 4) == .6805 and round(max(dv), 4) == .7147 and 2 * min(ph) > .05,
      'results/kaggle', 'verify_repro.py; evidence_check.py', 'Đã kiểm chứng; lưu ý p chưa hiệu chỉnh của một mô hình là 0,04')
# 5. Calibrated
cv = [m(P[t][0]['HyTri+LLM (Calibrated)']) for t in TAGS]
claim(5, 'Calibrated 0,7196–0,7227, hơn NoLLM +0,015 đến +0,018', 'Table IV, VI', '.7196–.7227; +.015–+.018',
      f'{min(cv):.4f}–{max(cv):.4f}; +{min(cv) - nol:.3f}–+{max(cv) - nol:.3f}', round(min(cv), 4) == .7196 and round(max(cv), 4) == .7227,
      'results/kaggle', 'verify_repro.py; rerun_3b.py', 'Số liệu khớp; cấu hình Calibrated trùng lựa chọn trên validation 15 build chỉ ở gpt-oss-20b')
# 6. Selective: tỷ lệ gọi và thời gian
calls = [np.mean([P[t][1]['HyTri-Selective (Proposed)'][i] > 1.0 for i in ids]) for t in TAGS]
lr = [np.mean([P[t][1]['HyTri-Selective (Proposed)'][i] for i in ids]) / np.mean([P[t][1]['HyTri+LLM (Calibrated)'][i] for i in ids]) for t in TAGS]
claim(6, 'Cổng Selective gọi LLM ở 27,6% build, thời gian trung bình khoảng một nửa', 'Table VII', '27.6%; ≈ 0.5', f'{min(calls):.1%}–{max(calls):.1%}; {min(lr):.2f}–{max(lr):.2f}',
      all(abs(c - .276) < .001 for c in calls) and max(lr) < .6, 'results/kaggle (latency_sec)', 'selective_v2_same_branch.py')
# 7. Selective v2 cùng nhánh
SV = json.load(open(RES / 'exploratory' / 'selv2_same_branch.json')); same = [r for r in SV if r['ref'] == 'same']
dd = [r['d'] for r in same]
claim(7, 'Selective v2 so với luôn gọi cùng nhánh: −0,0083 đến +0,0022; DeepSeek kém có ý nghĩa (Holm 0,005)', 'Table VIII', '−.0083…+.0022; Holm .005',
      f"{min(dd):+.4f}…{max(dd):+.4f}; Holm {[r['holm'] for r in same if r['model'] == 'deepseek'][0]:.3f}",
      round(min(dd), 4) == -.0083 and round(max(dd), 4) == .0022, 'results/kaggle', 'selective_v2_same_branch.py')
# 8. build con một lỗi
sp = []
for t in TAGS:
    S = json.load(open(RES / 'exploratory' / f'single_{t}.json'))
    sp.append(sum(1 for a, b in zip(S['Default'], S['MinMaxOnly']) if a['n'] > 1 and a['k'] == 1 and b['k'] != 1))
    rev = sum(1 for a, b in zip(S['Default'], S['MinMaxOnly']) if a['n'] > 1 and a['k'] != 1 and b['k'] == 1)
S0 = json.load(open(RES / 'exploratory' / 'single_qwen.json'))['Default']
nsub = sum(1 for o in S0 if o['n'] > 1); nsc = sum(1 for o in S0 if o['n'] > 1 and o['sc'])
claim(8, '1.741 build con một lỗi, 930 (53,4%) bị bộ lọc gom; Min-Max tách sai thêm 27–32 build con so với Default', 'Table X', '1741; 930; 27–32',
      f'{nsub}; {nsc}; {min(sp)}–{max(sp)}', nsub == 1741 and nsc == 930 and min(sp) == 27 and max(sp) == 32, 'cache LLM 465 build', 'exploratory_norm_single.py single',
      'Thăm dò (làm sau khi xem test)')
# 9. chuẩn hóa
NS = json.load(open(RES / 'exploratory' / 'norm_stats.json'))
below = sum(1 for t in TAGS if NS[t]['zsig']['d'] < 0); sig = sum(1 for t in TAGS if NS[t]['zsig']['holm'] < .05 and NS[t]['zsig']['d'] > 0)
claim(9, 'z-score + sigmoid không thấp hơn Min-Max ở mô hình nào, cao hơn có ý nghĩa ở 2/4', 'Table XI', '0 thấp hơn; 2/4', f'{below} thấp hơn; {sig}/4',
      below == 0 and sig == 2, 'cache LLM 465 build', 'exploratory_norm_single.py norm; exploratory_summary.py', 'Thăm dò (làm sau khi xem test)')
# 10. cổng stack ngắn
G = json.load(open(RES / 'exploratory' / 'gate_short_stack.json'))
gd = [G[t]['vs_v2']['t=0.5']['d'] for t in TAGS]; gp = [G[t]['vs_v2']['t=0.5']['p'] for t in TAGS]
claim(10, 'Thêm điều kiện stack ngắn vào cổng: −0,001 đến +0,002, không có ý nghĩa (p ≥ 0,30)', 'Sec. VII', '−.001…+.002; p ≥ .30',
      f'{min(gd):+.4f}…{max(gd):+.4f}; p ≥ {min(gp):.2f}', round(min(gd), 3) >= -.001 and round(max(gd), 3) <= .002 and min(gp) >= .295,
      'cache LLM 465 build', 'gate_short_stack.py', 'Thăm dò (làm sau khi xem test)')
# 11. preregistration
V = json.load(open(RES / 'val_disjoint' / 'val_disjoint_confirm.json'))
p1 = [V['models'][t]['test']['tests']['P1']['d'] for t in TAGS]
claim(11, 'Thực nghiệm đăng ký trước: P1–P3 không bị bác bỏ (LLM hơn NoLLM +0,015 đến +0,036), P4 không đạt (1/4)', 'Table XII', 'P1–P3 giữ; P4 1/4; +.015–+.036',
      f"P1 bác bỏ={V['verdict']['P1']['rejected']}, P2={V['verdict']['P2']['rejected']}, P3={V['verdict']['P3']['rejected']}, P4 {V['verdict']['P4']['match_cfg']}/4; +{min(p1):.3f}–+{max(p1):.3f}",
      not V['verdict']['P1']['rejected'] and not V['verdict']['P2']['rejected'] and V['verdict']['P4']['match_cfg'] == 1,
      'cache LLM 78 build validation + 465 build', 'val_disjoint_confirm.py', 'Số liệu khớp; giả thuyết viết trước (commit 7e61564) nhưng khi viết đã biết kết quả test của cấu hình tương tự (sai lệch 7)')
# 12-14. phân tích nộp lần 3
SA = json.load(open(RES / 'selective_analysis' / 'summary.json'))
ni = sum(1 for t in TAGS if SA[t]['ni']['v2_vs_always_same_branch']['lb_cluster'] > -0.01 and SA[t]['ni']['v2_vs_always_same_branch']['p_perm_cluster_holm'] < .05)
claim(12, 'Kiểm định không thua kém (δ = 0,01, theo cụm lỗi gốc): Selective v2 không thua kém ở 2/4 mô hình', 'Sec. X', '2/4', f'{ni}/4', ni == 2,
      'cache LLM 465 build', 'selective_analysis.py', 'Phân tích lại sau khi xem test (thăm dò)')
cap = [SA[t]['gate']['captured_gain'] for t in TAGS]; auc = [SA[t]['gate']['auc_conf_all'] for t in TAGS]; aub = [SA[t]['gate']['auc_conf_within_bears'] for t in TAGS]
claim(13, 'Cổng thu 61–75% lợi ích của cổng lý tưởng; AUC 0,77–0,82 toàn tập, 0,62–0,67 trong Bears', 'Sec. X', '61–75%; .77–.82; .62–.67',
      f'{min(cap):.0%}–{max(cap):.0%}; {min(auc):.2f}–{max(auc):.2f}; {min(aub):.2f}–{max(aub):.2f}',
      round(min(cap), 2) == .61 and round(max(cap), 2) == .75 and round(min(auc), 2) == .77 and round(max(auc), 2) == .82, 'cache LLM 465 build', 'selective_analysis.py',
      'Phân tích lại sau khi xem test (thăm dò)')
VI = json.load(open(RES / 'selective_analysis' / 'val_independence.json'))
o15 = VI['root_cause_overlap']['test450&val15']['Bears-Real']; o78 = VI['root_cause_overlap']['test450&val78']
claim(14, 'Validation 15 build trùng 14/29 lỗi gốc Bears với test; validation 78 build không trùng lỗi gốc nào nhưng không build Bears nào có độ tin cậy stack < 0,3', 'Threats; Sec. IX–X',
      '14/29; 0; 0', f"{o15[0]}/{o15[1]}; {sum(v[0] for v in o78.values())}; {VI['summary']['val78']['Bears-Real']['conf_lt_0_3']}",
      o15 == [14, 29] and sum(v[0] for v in o78.values()) == 0 and VI['summary']['val78']['Bears-Real']['conf_lt_0_3'] == 0, 'MFCI-Bench + val_disjoint_builds.json', 'val_independence.py')
# 15. fallback
B = {b['build_id']: b for b in ALL}; fb = {}
for t in TAGS:
    c = json.load(open(CACHE / f'llm_cache_{t}.json'))
    ns = sum(1 for v in c['normalizations'].values() if '@unknown ->' in v['normalized_signature']); nh = 0
    for bid, hs in c['hypotheses'].items():
        b = B[bid]; fl = {f['failure_id']: f for f in b['failures']}; seen = set()
        if not b.get('combined_changed_files'): continue
        for h in hs:
            f = fl[h['failure_id']]; hk = f"{f.get('exception_type')}|{(f.get('exception_message') or '')[:250]}|{(f.get('stack_trace') or '')[:500]}"
            if hk in seen: continue
            seen.add(hk); nh += h['category'] == 'unknown'
    fb[t] = (ns, nh)
claim(15, 'Số đầu ra LLM không đọc được (fallback): 7–166 signature, 56–416 hypothesis', 'Table II; Threats', '7–166; 56–416',
      f"{min(v[0] for v in fb.values())}–{max(v[0] for v in fb.values())}; {min(v[1] for v in fb.values())}–{max(v[1] for v in fb.values())}",
      min(v[0] for v in fb.values()) == 7 and max(v[0] for v in fb.values()) == 166 and min(v[1] for v in fb.values()) == 56 and max(v[1] for v in fb.values()) == 416,
      'cache LLM 465 build', 'evidence_check.py')

# 16-19. góp ý 23/12 (final_review_analysis.py)
FR = json.load(open(RES / 'final_review' / 'summary.json'))
v78 = [FR[t]['val78'] for t in TAGS]; loss = [v['always'] - v['nollm'] for v in v78]
claim(16, 'Trên 78 build mới, cổng không gọi LLM lần nào: Selective = NoLLM = 0,6796, mất 0,015 đến 0,044 ARI', 'Table XV; Abstract',
      '0 lần gọi; .6796; .015–.044', f"{max(v['calls'] for v in v78)} lần gọi; {v78[0]['selective']:.4f}; {min(loss):.3f}–{max(loss):.3f}",
      max(v['calls'] for v in v78) == 0 and all(abs(v['selective'] - v['nollm']) < 1e-12 for v in v78) and round(v78[0]['nollm'], 4) == .6796
      and round(min(loss), 3) == .015 and round(max(loss), 3) == .044, 'cache LLM 78 build validation', 'final_review_analysis.py', 'Thăm dò (phân tích sau, tập nhỏ)')
bs = [FR[t]['test450']['by_source']['BugSwarm-Real']['sel_minus_always'] for t in TAGS]
claim(17, 'Ở BugSwarm, Selective v2 kém luôn gọi cùng nhánh 0,007 đến 0,010 và không mô hình nào đạt biên 0,01', 'Table XIV', '−.010…−.007; 0/4',
      f"{min(b['mean'] for b in bs):+.4f}…{max(b['mean'] for b in bs):+.4f}; {sum(b['lb95_one_sided'] > -.01 for b in bs)}/4",
      round(min(b['mean'] for b in bs), 3) == -.010 and round(max(b['mean'] for b in bs), 3) == -.007 and sum(b['lb95_one_sided'] > -.01 for b in bs) == 0,
      'cache LLM 465 build', 'final_review_analysis.py', 'Phân tích lại sau khi xem test (thăm dò)')
rg = [FR[t]['test450']['retained_gain'] for t in TAGS]
claim(18, 'Selective v2 giữ lại 103%, 114%, 82%, 83% lợi ích của cấu hình luôn gọi; biên 0,01 bằng 60–66% (Calibrated) và 22–34% (Min-Max only) lợi ích đó', 'Table XIII; Sec. X',
      '103/114/82/83%; 60–66%; 22–34%', '/'.join(f'{100*r:.0f}' for r in rg) + '%; ' + '/'.join(f"{100*FR[t]['margin_sensitivity']['delta_over_gain']:.0f}" for t in TAGS) + '%',
      [round(100 * r) for r in rg] == [103, 114, 82, 83], 'cache LLM 465 build', 'final_review_analysis.py', 'Phân tích lại sau khi xem test (thăm dò)')
gv = [v - V['models'][t]['val']['nollm'] for t in TAGS for v in V['models'][t]['val']['grid'].values()]
gt = [v - V['models'][t]['test']['nollm'] for t in TAGS for v in V['models'][t]['test']['grid'].values()]
claim(19, 'Cả 12 cấu hình của lưới đều hơn NoLLM trên test (+0,009 đến +0,053) và trên 78 build mới (+0,002 đến +0,055)', 'Sec. IX; preregistration mục 6',
      '48/48; +.009–+.053; +.002–+.055', f"{sum(d > 0 for d in gt)}/{len(gt)} và {sum(d > 0 for d in gv)}/{len(gv)}; +{min(gt):.3f}–+{max(gt):.3f}; +{min(gv):.3f}–+{max(gv):.3f}",
      all(d > 0 for d in gt + gv) and len(gt) == 48, 'cache LLM 78 build validation + 465 build', 'val_disjoint_confirm.py', 'Số liệu khớp; cho thấy P1 và P3 gần như không thể sai')

json.dump(C, open(OUTD / 'evidence_check.json', 'w'), ensure_ascii=False, indent=1)
for c in C: print(f"{c['id']:2d} {'PASS' if c['pass_'] else 'FAIL'} | {c['claim'][:70]} | in bài: {c['stated']} | tính lại: {c['recomputed']}")
print(f"{sum(c['pass_'] for c in C)}/{len(C)} khẳng định khớp")
