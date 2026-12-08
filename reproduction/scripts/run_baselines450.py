from _paths import *  # noqa
import sys, json, csv
import run_evaluation as E
from hytri.baselines.methods import TraceSimOfficialClusterer, PWOverlapClusterer, RebucketClusterer, BuildSheriffClusterer
builds = [b for b in json.load(open(FULL465)) if b['split'] == 'test']
bl = {"TraceSim": TraceSimOfficialClusterer(distance_threshold=0.5), "PWOverlap": PWOverlapClusterer(distance_threshold=0.5),
      "ReBucket": RebucketClusterer(distance_threshold=0.5)}
bs = BuildSheriffClusterer()
rows = []
for b in builds:
    fr = b['failures']; fl = E.convert_to_instances(fr); gt = E.get_ground_truth_labels(fr)
    for m, c in bl.items():
        rows.append({'method': m, 'build_id': b['build_id'], 'source': b['source'], **E.evaluate_baseline(c, fl, gt)})
    bs.set_changes(b.get('combined_changed_files', []), b.get('combined_file_diffs', {}))
    rows.append({'method': 'BuildSheriff', 'build_id': b['build_id'], 'source': b['source'], **E.evaluate_baseline(bs, fl, gt)})
keys = ['method', 'build_id', 'source', 'ari', 'nmi', 'bcubed_precision', 'bcubed_recall', 'bcubed_f1']
with open(RES / 'full450_baselines.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
import numpy as np
for m in ['BuildSheriff', 'ReBucket', 'PWOverlap', 'TraceSim']:
    v = [r for r in rows if r['method'] == m]
    print(m, round(np.mean([r['ari'] for r in v]), 4), round(np.mean([r['nmi'] for r in v]), 4), round(np.mean([r['bcubed_f1'] for r in v]), 4),
          [round(np.mean([r['ari'] for r in v if r['source'] == s]), 4) for s in ['Defects4J-Real', 'Bears-Real', 'BugSwarm-Real']])
