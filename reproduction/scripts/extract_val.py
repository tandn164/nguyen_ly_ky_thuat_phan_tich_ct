from _paths import *  # noqa
import json, gzip, io, sys, zstandard
val = {'defects4j': ['synthetic_defects4j_0429','synthetic_defects4j_0716','synthetic_defects4j_2190','synthetic_defects4j_2199','synthetic_defects4j_3344'],
       'bears': ['synthetic_bears_0858','synthetic_bears_12608','synthetic_bears_1429','synthetic_bears_4391','synthetic_bears_6679'],
       'bugswarm': ['synthetic_bugswarm_0430','synthetic_bugswarm_0717','synthetic_bugswarm_2191','synthetic_bugswarm_2200','synthetic_bugswarm_3345']}
out = {}
for s, ids in val.items():
    want = set(ids)
    dctx = zstandard.ZstdDecompressor(max_window_size=2**31)
    with open(MFCI_FULL / f'{s}_synthetic_builds.jsonl.zst', 'rb') as fh:
        r = io.TextIOWrapper(dctx.stream_reader(fh), encoding='utf-8')
        for line in r:
            if '"build_id"' not in line: continue
            i = line.find('"build_id"'); bid = line[i:i+60].split('"')[3]
            if bid in want:
                out[bid] = json.loads(line); want.discard(bid)
                if not want: break
    print(s, 'missing', want)
json.dump(out, open(DATA / 'val15_raw.json', 'w'))
print(len(out), sum(len(b['failures']) for b in out.values()))
