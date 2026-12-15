# HyTri VAL-DISJOINT run (78 root-cause-disjoint validation builds, preregistration 2.4; LLM cache only, no eval) - Nhom 6KH IT5440
# LLM/embedding generation copied from notebooks/kaggle_run_llm_cache.ipynb (same prompts, greedy, fp16,
# BATCH_SIZE=16, norm 96 tok / hyp 110 tok, no reasoning). Resumable: one JSONL line per finished build.
import glob, json, os, re, shutil, subprocess, sys, tarfile, time
from pathlib import Path

MODEL_NAME = os.environ.get("TEST_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")          # HF id or local Kaggle Models path (glob allowed)
TAG = "qwen_valdisjoint"  # output: llm_cache_qwen_valdisjoint.json
EMBEDDING_NAME = os.environ.get("TEST_EMBEDDING", "BAAI/bge-large-en-v1.5")  # env override only for local box test
INCLUDE_REASONING = False
BATCH_SIZE = 16
LLM_TIME_BUDGET_SEC = float(os.environ.get("LLM_TIME_BUDGET_SEC", float("5.0") * 3600))  # stop LLM loop, leave time for eval+save
MAX_BUILDS = int(os.environ.get("MAX_BUILDS", "0"))  # 0 = all
PILOT30_IDS = set("synthetic_defects4j_0204,synthetic_defects4j_0712,synthetic_defects4j_0839,synthetic_defects4j_0912,synthetic_defects4j_1143,synthetic_defects4j_1828,synthetic_defects4j_2006,synthetic_defects4j_2253,synthetic_defects4j_4467,synthetic_defects4j_4837,synthetic_bears_0409,synthetic_bears_1679,synthetic_bears_1824,synthetic_bears_2286,synthetic_bears_3657,synthetic_bears_4012,synthetic_bears_4506,synthetic_bears_10476,synthetic_bears_12066,synthetic_bears_12149,synthetic_bugswarm_0204,synthetic_bugswarm_0260,synthetic_bugswarm_0712,synthetic_bugswarm_0839,synthetic_bugswarm_0912,synthetic_bugswarm_1143,synthetic_bugswarm_1828,synthetic_bugswarm_2006,synthetic_bugswarm_2253,synthetic_bugswarm_3456".split(","))
T_START = time.time()
WORK = Path(os.environ.get("TEST_WORK", "/kaggle/working")); WORK.mkdir(exist_ok=True)
PARTS = WORK / f"llm_parts_{TAG}.jsonl"
LOG = WORK / f"progress_{TAG}.csv"

def sh(cmd):
    print("$", cmd, flush=True); return subprocess.run(cmd, shell=True, check=False)

# ---------- locate inputs ----------
inp = Path(os.environ.get("TEST_INPUT", "/kaggle/input"))
print("inputs:", [str(p) for p in inp.rglob("*") if p.is_file() and p.stat().st_size > 0][:60], flush=True)
code_tar = next(iter(inp.rglob("hytri_code.tar.gz")), None)
CODE = Path("/kaggle/temp/code") if Path("/kaggle/temp").exists() else Path("/tmp/code")
if code_tar:
    CODE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(code_tar) as t: t.extractall(CODE, filter="data")
else:
    d = next(iter(inp.rglob("run_full_benchmark.py")), None)
    if d:  # code only needed for eval, which is skipped here
        shutil.copytree(d.parent.parent, CODE, dirs_exist_ok=True)
DATASET_PATH = str(next(iter(inp.rglob("val_disjoint_builds.json"))))
BASELINES = str(next(iter(inp.rglob("full450_baselines.csv")), ""))  # not used: eval skipped for validation
print("dataset:", DATASET_PATH, "| baselines:", BASELINES, "| code:", CODE, flush=True)

# resume: seed parts from a previous version's output attached as input
if not PARTS.exists():
    prev = [p for p in inp.rglob(f"llm_parts_{TAG}.jsonl")]
    if prev:
        shutil.copy(prev[0], PARTS); print("seeded resume parts from", prev[0], flush=True)

# ---------- libs ----------
for _mod, _pkg in [("sentence_transformers", "sentence-transformers"), ("accelerate", "accelerate")]:
    try:
        __import__(_mod)
    except Exception:
        sh(f"pip install -q {_pkg}")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
import transformers
print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)

if MODEL_NAME.startswith("find:"):
    key = MODEL_NAME[5:].lower()
    hits = sorted(str(c.parent) for c in inp.rglob("config.json") if key in str(c).lower() and "original" not in str(c))
    assert hits, f"attached model not found under /kaggle/input for key {key!r}"
    MODEL_NAME = hits[0]
if not torch.cuda.is_available() and not os.environ.get("TEST_ALLOW_CPU"):
    raise SystemExit("ABORT: no CUDA GPU in this session (GPU not granted). Not running a 7B model on CPU.")
print("MODEL:", MODEL_NAME, flush=True)

# ---------- load done parts ----------
cache = {"meta": {"model_name": MODEL_NAME, "embedding_name": EMBEDDING_NAME, "include_reasoning": INCLUDE_REASONING,
                  "dataset_path": DATASET_PATH, "tag": TAG},
         "normalizations": {}, "hypotheses": {}, "embeddings": {}, "build_timings": {}}
if PARTS.exists():
    good = []
    for line in PARTS.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue  # torn last line
        good.append(line)
        cache["normalizations"].update(r["normalizations"]); cache["embeddings"].update(r["embeddings"])
        cache["hypotheses"][r["build_id"]] = r["hypotheses"]; cache["build_timings"][r["build_id"]] = r["timing"]
    PARTS.write_text("".join(l + "\n" for l in good), encoding="utf-8")
    print(f"resume: {len(cache['hypotheses'])} builds already done", flush=True)

builds = json.loads(Path(DATASET_PATH).read_text(encoding="utf-8"))
if MAX_BUILDS > 0:
    # smoke mode: first N builds of each source (test split) + nothing else
    per = {}
    sel = []
    for b in builds:
        if b["split"] != "test": continue
        if per.get(b["source"], 0) < MAX_BUILDS:
            per[b["source"]] = per.get(b["source"], 0) + 1; sel.append(b)
    builds = sel
if MAX_BUILDS == 0:
    # order for graceful partial runs (GPU quota): 15 validation, then round-robin D4J/Bears/BugSwarm test builds
    # (pilot's 30 test builds first within each source), so any prefix is balanced across datasets.
    val = [b for b in builds if b["split"] != "test"]
    per_src = {}
    for b in builds:
        if b["split"] == "test":
            per_src.setdefault(b["source"], []).append(b)
    for k in per_src:
        per_src[k].sort(key=lambda b: (b["build_id"] not in PILOT30_IDS,))
    rr = []
    for i in range(max([len(v) for v in per_src.values()] or [0])):
        for k in ["Defects4J-Real", "Bears-Real", "BugSwarm-Real"]:
            if i < len(per_src.get(k, [])):
                rr.append(per_src[k][i])
    builds = val + rr
todo = [b for b in builds if b["build_id"] not in cache["hypotheses"]]
print(f"builds total={len(builds)} todo={len(todo)}", flush=True)

if todo:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} | GPUs: {torch.cuda.device_count()}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=(torch.float32 if os.environ.get("TEST_ALLOW_CPU") else torch.float16), device_map="auto", trust_remote_code=True)
    model.eval()
    embedder = SentenceTransformer(EMBEDDING_NAME, device=device)
    print(f"models loaded at +{time.time()-T_START:.0f}s", flush=True)

def build_norm_key(fl):
    return f"{fl.get('exception_type')}|{fl.get('exception_message','')[:300]}|{fl.get('stack_trace','')[:800]}"

def extract_json(text):
    text = text.strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        raw = m.group(0)
        try:
            return json.loads(raw)
        except Exception:
            cleaned = re.sub(r",\s*\}", "}", raw)
            try:
                return json.loads(cleaned)
            except Exception:
                pass
    return {}

def format_chat(system_msg, user_msg):
    msgs = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return f"System: {system_msg}\n\nUser: {user_msg}\n\nAssistant:"

@torch.inference_mode()
def generate_batch(prompts, max_new_tokens):
    outputs = []
    for i in range(0, len(prompts), BATCH_SIZE):
        chunk = prompts[i:i + BATCH_SIZE]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        prompt_len = enc["input_ids"].shape[1]
        outputs.extend(tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True))
    return outputs

def make_norm_prompt(fl):
    sys_p = "You normalize CI test failures into concise JSON. Return ONLY valid JSON."
    usr_p = (f"Test: {fl.get('test_name','')}\n"
             f"Exception: {fl.get('exception_type','Unknown')}: {(fl.get('exception_message') or '')[:300]}\n"
             f"Stack trace:\n{(fl.get('stack_trace') or '')[:600]}\n\n"
             'Return JSON: {"category": "<short type>", "normalized_signature": "<Exception>@<Class.method> -> <concise cause>"}')
    return format_chat(sys_p, usr_p)

def pick_diff_snippet(fl, changed_files, file_diffs):
    st = (fl.get("stack_trace") or "").lower()
    picked = []
    for cf in changed_files:
        base = cf.split("/")[-1].replace(".java", "").replace(".py", "").lower()
        if base and base in st and cf in file_diffs:
            picked.append((cf, file_diffs[cf]))
    if not picked:
        for cf in changed_files[:3]:
            if cf in file_diffs:
                picked.append((cf, file_diffs[cf]))
    parts = []
    for cf, diff in picked[:2]:
        lines = [ln for ln in (diff or "").splitlines()[:16]]
        parts.append(f"File: {cf}\n" + "\n".join(lines))
    return "\n\n".join(parts)[:1200]

def make_hyp_prompt(fl, changed_files, file_diffs, include_reasoning):
    sys_p = "You diagnose CI test failures given changed files and diff. Return ONLY valid JSON."
    files_str = "\n".join(f"- {f}" for f in changed_files[:15])
    diff_str = pick_diff_snippet(fl, changed_files, file_diffs)
    schema = ('{"suspected_change": "<exact path from Changed files or null>", '
              '"mechanism": "<concise root cause mechanism>", "confidence": 0.0-1.0, '
              '"reasoning": "<brief step-by-step reasoning>"}' if include_reasoning
              else '{"suspected_change": "<exact path from Changed files or null>", '
                   '"mechanism": "<concise root cause mechanism>", "confidence": 0.0-1.0}')
    usr_p = (f"Changed files:\n{files_str}\n\n"
             f"Relevant diff:\n{diff_str}\n\n"
             f"Failure:\nTest: {fl.get('test_name','')}\n"
             f"Exception: {fl.get('exception_type','Unknown')}: {(fl.get('exception_message') or '')[:250]}\n"
             f"Stack:\n{(fl.get('stack_trace') or '')[:500]}\n\n"
             f"Return JSON: {schema}")
    return format_chat(sys_p, usr_p)

norm_max_tok = 96
hyp_max_tok = 220 if INCLUDE_REASONING else 110
if not LOG.exists():
    LOG.write_text("idx,build_id,source,num_failures,llm_total_sec,n_norm_prompts,n_hyp_prompts,norm_fallbacks,hyp_fallbacks,wall_elapsed_sec\n")
stopped_early = False
for idx, b in enumerate(todo, 1):
    if time.time() - T_START > LLM_TIME_BUDGET_SEC:
        print(f"TIME BUDGET reached after {idx-1} new builds; stopping LLM loop (resume with a new version).", flush=True)
        stopped_early = True; break
    bid = b["build_id"]
    t0 = time.perf_counter()
    failures = b["failures"]
    changed_files = b.get("combined_changed_files") or []
    file_diffs = b.get("combined_file_diffs") or {}
    new_norm, new_emb = {}, {}
    mk, mp, mf, seen = [], [], [], set()
    for fl in failures:
        nk = build_norm_key(fl)
        if nk not in cache["normalizations"] and nk not in seen:
            seen.add(nk); mk.append(nk); mp.append(make_norm_prompt(fl)); mf.append(fl)
    nfb = 0
    if mp:
        for nk, fl, raw in zip(mk, mf, generate_batch(mp, norm_max_tok)):
            js = extract_json(raw)
            sig = js.get("normalized_signature")
            if not sig or not isinstance(sig, str):
                nfb += 1
                sig = f"{fl.get('exception_type','Unknown')}@unknown -> {(fl.get('exception_message') or '')[:50]}"
            v = {"category": str(js.get("category") or "unknown")[:60], "normalized_signature": sig[:240]}
            cache["normalizations"][nk] = v; new_norm[nk] = v
    hmap, hk_l, hp_l, hf_l = {}, [], [], []
    for fl in failures:
        hk = f"{fl.get('exception_type')}|{(fl.get('exception_message') or '')[:250]}|{(fl.get('stack_trace') or '')[:500]}"
        if hk not in hmap:
            hmap[hk] = None; hk_l.append(hk); hp_l.append(make_hyp_prompt(fl, changed_files, file_diffs, INCLUDE_REASONING)); hf_l.append(fl)
    hfb = 0
    if changed_files and hp_l:
        for hk, fl, raw in zip(hk_l, hf_l, generate_batch(hp_l, hyp_max_tok)):
            js = extract_json(raw)
            sc = js.get("suspected_change")
            if isinstance(sc, str) and sc.strip().lower() in ("null", "none", ""):
                sc = None
            mech = js.get("mechanism")
            if not mech or not isinstance(mech, str):
                hfb += 1
                hmap[hk] = {"suspected_change": sc, "mechanism": f"Failure in {fl.get('exception_type','test')}",
                            "confidence": 0.1, "category": "unknown", "reasoning": ""}
            else:
                try:
                    conf = float(js.get("confidence", 0.5))
                except Exception:
                    conf = 0.5
                hmap[hk] = {"suspected_change": sc, "mechanism": mech[:240], "confidence": max(0.0, min(1.0, conf)),
                            "category": "llm", "reasoning": str(js.get("reasoning") or "")[:300]}
    else:
        for hk, fl in zip(hk_l, hf_l):
            hmap[hk] = {"suspected_change": None, "mechanism": f"Failure in {fl.get('exception_type','test')}",
                        "confidence": 0.1, "category": "unknown", "reasoning": ""}
    build_hyps, to_embed = [], set()
    for fl in failures:
        sig = cache["normalizations"][build_norm_key(fl)]["normalized_signature"]
        if sig not in cache["embeddings"]:
            to_embed.add(sig)
        hk = f"{fl.get('exception_type')}|{(fl.get('exception_message') or '')[:250]}|{(fl.get('stack_trace') or '')[:500]}"
        hd = hmap[hk]
        if hd["mechanism"] not in cache["embeddings"]:
            to_embed.add(hd["mechanism"])
        build_hyps.append({"failure_id": fl["failure_id"], **hd})
    if to_embed:
        tl = list(to_embed)
        vecs = embedder.encode(tl, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        for t_str, v in zip(tl, vecs):
            e = [round(float(x), 5) for x in v]; cache["embeddings"][t_str] = e; new_emb[t_str] = e
    elapsed = time.perf_counter() - t0
    timing = {"llm_total_sec": round(elapsed, 3), "num_failures": len(failures)}
    cache["hypotheses"][bid] = build_hyps; cache["build_timings"][bid] = timing
    with open(PARTS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"build_id": bid, "normalizations": new_norm, "embeddings": new_emb,
                            "hypotheses": build_hyps, "timing": timing}, ensure_ascii=False) + "\n"); f.flush(); os.fsync(f.fileno())
    with open(LOG, "a") as f:
        f.write(f"{idx},{bid},{b['source']},{len(failures)},{elapsed:.3f},{len(mp)},{len(hp_l) if changed_files else 0},{nfb},{hfb},{time.time()-T_START:.0f}\n")
    print(f"[{idx:3d}/{len(todo)}] {bid:<32} {b['source']:<15} failures={len(failures):3d} | {elapsed:7.2f}s | wall {(time.time()-T_START)/60:6.1f} min", flush=True)

cache_path = WORK / f"llm_cache_{TAG}.json"
cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
print(f"cache: {len(cache['hypotheses'])} builds -> {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB)", flush=True)

# ---------- evaluation (CPU, scripts/run_rqs_clean.py logic) ----------
pass  # eval skipped; was: sh("pip install -q openai rank-bm25 hdbscan pydantic 2>&1 | tail -1")
res = WORK / "results"; res.mkdir(exist_ok=True)
ds = DATASET_PATH
if MAX_BUILDS > 0:
    ids = WORK / "smoke_ids.txt"; ids.write_text("\n".join(b["build_id"] for b in builds)); extra = f"--only-ids {ids}"
else:
    extra = ""
r = None if True else sh(f"cd {CODE} && {sys.executable} scripts/run_full_benchmark.py --dataset {ds} --cache {cache_path} "
       f"--baselines {BASELINES} --out-dir {res} --tag {TAG} {extra} 2>&1 | tee {res}/{TAG}_eval_log.txt")
(WORK / f"STATUS_{TAG}.txt").write_text(
    f"builds_done={len(cache['hypotheses'])} of {len(builds)}; stopped_early={stopped_early}; wall_min={(time.time()-T_START)/60:.1f}\n")
# remove big temp copies from output
print("DONE", flush=True)
