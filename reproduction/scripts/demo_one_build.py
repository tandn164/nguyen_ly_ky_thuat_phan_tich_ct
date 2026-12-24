"""Ví dụ nhỏ (dưới 1 phút, CPU): chạy HyTri trên một build từ cache LLM đã lưu (chế độ Replay),
in ARI của 4 cấu hình và so với kết quả Kaggle đã lưu. Dùng để trình diễn khi bảo vệ.
Chạy từ gốc kho: python reproduction/scripts/demo_one_build.py [build_id] [tag]
Mặc định: synthetic_bears_0409 (build Bears có stack cụt, cổng Selective gọi LLM), tag qwen.
Cũng chạy được build của tập 78 build mới, ví dụ: demo_one_build.py synthetic_bears_8110 qwen
(độ tin cậy 0,50 nên cổng bỏ qua, nhưng LLM nâng ARI từ 0,000 lên 0,571)."""
from _paths import *  # noqa
import sys, json, csv
import run_rqs_clean as R

bid = sys.argv[1] if len(sys.argv) > 1 else 'synthetic_bears_0409'
tag = sys.argv[2] if len(sys.argv) > 2 else 'qwen'
b = next((x for x in json.load(open(FULL465)) if x['build_id'] == bid), None)
val78 = b is None
if val78:  # build thuộc tập 78 build không trùng lỗi gốc
    b = next(x for x in json.load(open(DATA / 'val_disjoint_builds.json')) if x['build_id'] == bid)
cache = json.load(open(CACHE / (f'llm_cache_{tag}_valdisjoint.json' if val78 else f'llm_cache_{tag}.json')))
it = R.precompute_builds([b], cache)[0]
conf = max(it['base_signals'].get_confidence('pdm'), it['base_signals'].get_confidence('overlap'))
print(f"build {bid} ({b['source']}), {it['num_failures']} failure, {it['num_true_clusters']} lỗi gốc; "
      f"độ tin cậy stack = {conf:.3f}; bộ lọc độ phức tạp: {'gom 1 cụm' if it['short_circuit'] else 'không'}")
print(f"Cổng Selective (conf < 0,3): {'GỌI LLM' if (not it['short_circuit'] and conf < 0.3) else 'bỏ qua LLM (dùng NoLLM)'}")
CFG = {'HyTri-NoLLM': dict(weights=R.CODE_DEFAULT, use_sem=False, hyp_mode='none'),
       'HyTri+LLM (Default)': dict(weights=R.CODE_DEFAULT, use_sem=True, hyp_mode='llm', sem_cal='none'),
       'Ablation: Default + Min-Max only': dict(weights=R.CODE_DEFAULT, use_sem=True, hyp_mode='llm', sem_cal='minmax'),
       'HyTri+LLM (Calibrated)': dict(weights=R.STATIC_BALANCED, use_sem=True, hyp_mode='llm', sem_cal='minmax', disagreement_penalty=0.1)}
if val78:
    print('(build thuộc tập 78 build mới; không có bảng Kaggle theo build để so, chỉ in ARI)')
    for name, cfg in CFG.items():
        m, _ = R.run_build(it, **cfg)
        print(f"  {name:34s} ARI = {m['ari']:.4f}")
    sys.exit(0)
saved = {r['method']: float(r['ari']) for r in csv.DictReader(open(KAGGLE / f'{tag}_per_build.csv')) if r['build_id'] == bid}
ok = True
for name, cfg in CFG.items():
    m, _ = R.run_build(it, **cfg)
    same = abs(m['ari'] - saved[name]) < 1e-9; ok &= same
    print(f"  {name:34s} ARI = {m['ari']:.4f}   (Kaggle đã lưu: {saved[name]:.4f}) {'khớp' if same else 'KHÁC'}")
print('KẾT QUẢ: khớp toàn bộ' if ok else 'KẾT QUẢ: có sai khác')
