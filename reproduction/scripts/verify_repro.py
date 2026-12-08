from _paths import *  # noqa
import sys, json, csv, numpy as np
import run_rqs_clean as R
tag = sys.argv[1] if len(sys.argv) > 1 else 'qwen'
cache_path = CACHE / f'llm_cache_{tag}.json'
builds = json.load(open(FULL465))
cache = json.load(open(cache_path))
prep = R.precompute_builds(builds, cache)
test = [x for x in prep if x['split'] == 'test']
cfgs = {
 'HyTri-NoLLM': dict(weights=R.CODE_DEFAULT, use_sem=False, hyp_mode='none'),
 'HyTri+LLM (Default)': dict(weights=R.CODE_DEFAULT, use_sem=True, hyp_mode='llm'),
 'HyTri+LLM (Calibrated)': dict(weights=R.STATIC_BALANCED, use_sem=True, hyp_mode='llm', sem_cal='minmax', disagreement_penalty=0.1),
 'HyTri-Selective (Proposed)': dict(weights=R.STATIC_BALANCED, use_sem=True, hyp_mode='llm', sem_cal='minmax', disagreement_penalty=0.1, selective=True),
}
team = {}
for r in csv.DictReader(open(KAGGLE / f'{tag}_per_build.csv')):
    team[(r['method'], r['build_id'])] = float(r['ari'])
for name, cfg in cfgs.items():
    rows, s = R.eval_set(test, **cfg)
    diffs = [abs(r['ari'] - team[(name, r['build_id'])]) for r in rows if (name, r['build_id']) in team]
    print(f"{name:<28} ours={s['ari']:.4f} matched={len(diffs)} maxdiff={max(diffs):.2e} n_mismatch={sum(d>1e-6 for d in diffs)}")
