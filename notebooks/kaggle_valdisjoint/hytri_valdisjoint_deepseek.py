# HyTri VAL-DISJOINT run (78 root-cause-disjoint validation builds, preregistration 2.4; LLM cache only, no eval) - Nhom 6KH IT5440
# DeepSeek-Coder-V2-Lite-Instruct via llama.cpp llama-server (GGUF Q5_K_M, model's own chat template via --jinja; no reasoning channel, plain content parsed).
# Prompts/parsing/caching otherwise identical to the Qwen kernel; LLM/embedding generation copied from notebooks/kaggle_run_llm_cache.ipynb (same prompts, greedy, fp16,
# BATCH_SIZE=16, norm 96 tok / hyp 110 tok, no reasoning). Resumable: one JSONL line per finished build.
import glob, json, os, re, shutil, subprocess, sys, tarfile, time
from pathlib import Path

MODEL_NAME = os.environ.get("TEST_MODEL", "bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF:DeepSeek-Coder-V2-Lite-Instruct-Q5_K_M.gguf")          # HF id or local Kaggle Models path (glob allowed)
TAG = "deepseek_valdisjoint"  # output: llm_cache_deepseek_valdisjoint.json
EMBEDDING_NAME = os.environ.get("TEST_EMBEDDING", "BAAI/bge-large-en-v1.5")  # env override only for local box test
INCLUDE_REASONING = False
BATCH_SIZE = 16  # Qwen batch; llama-server uses N_PARALLEL concurrent server slots instead
GGUF_REPO = "bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF"
GGUF_FILE = "DeepSeek-Coder-V2-Lite-Instruct-Q5_K_M.gguf"
GGUF_REVISION = "8f248fa2072348f77a8bc37754e470de1f61866e"
GGUF_SHA256 = "3de21719a8ffb4f6acc4b636d4ca38d882e0d0aa9a5d417106f985e0e0a4a735"  # 11,851,313,920 bytes (HF LFS oid)
N_PARALLEL = int(os.environ.get("N_PARALLEL", "8"))
CTX_PER_SLOT = 4096
REASONING_TOKEN_ALLOWANCE = 0  # no reasoning channel: same output budget as Qwen (norm 96 / hyp 110 tokens)
LLM_TIME_BUDGET_SEC = float(os.environ.get("LLM_TIME_BUDGET_SEC", float("11.0") * 3600))  # stop LLM loop, leave time for eval+save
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
from sentence_transformers import SentenceTransformer
import transformers
print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)

if False:
    key = MODEL_NAME[5:].lower()
    hits = sorted(str(c.parent) for c in inp.rglob("config.json") if key in str(c).lower() and "original" not in str(c))
    assert hits, f"attached model not found under /kaggle/input for key {key!r}"
    MODEL_NAME = hits[0]
if not torch.cuda.is_available() and not os.environ.get("TEST_ALLOW_CPU"):
    raise SystemExit("ABORT: no CUDA GPU in this session (GPU not granted). Not running the LLM on CPU.")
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
    NGPU = torch.cuda.device_count()
    print(f"Using device: {device} | GPUs: {NGPU}", flush=True)
    # ---- llama.cpp server: OFFICIAL prebuilt release binaries (no source build on Kaggle) ----
    # ggml-org/llama.cpp release b12831, ubuntu CUDA 12.8 x64 build + its cudart/cublas bundle (self-contained;
    # needs NVIDIA driver >= 570, Kaggle's CUDA 13 driver qualifies). sm_75 (T4) runs via the embedded compute_75 PTX
    # (JIT on first use, cached in CUDA_CACHE_PATH; CUDA lazy module loading keeps that incremental).
    LLAMA_REL = "b12831"
    LLAMA_ASSETS = {
        f"llama-{LLAMA_REL}-bin-ubuntu-cuda-12.8-x64.tar.gz": "90f08d43d252a15369cbc8e0835095c83b3ece223f4bcdf58f872d92782b558d",
        f"cudart-llama-{LLAMA_REL}-bin-ubuntu-cuda-12.8-x64.tar.gz": "8e11428947e84b409246c4248c0947c8e736cb7b539cc26f3d9d53fc3115468f",
    }
    BIN = None
    if not os.environ.get("TEST_LLAMA_SERVER_URL"):
        import hashlib, urllib.request as _ur
        LDIR = Path("/tmp/llama_rel"); LDIR.mkdir(exist_ok=True)
        t_b = time.time()
        for fn, sha in LLAMA_ASSETS.items():
            local = next(iter(inp.rglob(fn)), None)   # optional: same tarball attached as a dataset file
            dst = LDIR / fn
            if local:
                shutil.copy(local, dst)
            else:
                _ur.urlretrieve(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_REL}/{fn}", dst)
            h = hashlib.sha256(dst.read_bytes()).hexdigest()
            assert h == sha, f"sha256 mismatch for {fn}: {h}"
            with tarfile.open(dst) as t: t.extractall(LDIR, filter="data")
        BIN = LDIR / f"llama-{LLAMA_REL}" / "llama-server"
        CUDART = LDIR / f"cudart-llama-{LLAMA_REL}-bin-ubuntu-cuda-12.8-x64"
        os.chmod(BIN, 0o755)
        print(f"llama.cpp {LLAMA_REL} prebuilt ready in {time.time()-t_b:.0f}s", flush=True)
        r = subprocess.run(f"LD_LIBRARY_PATH={BIN.parent}:{CUDART} {BIN} --version", shell=True, capture_output=True, text=True)
        print(r.stdout[-500:], r.stderr[-1500:], flush=True)
        if r.returncode != 0:
            raise SystemExit("ABORT: prebuilt llama-server does not start on this image (see stderr above)")
    SERVER = os.environ.get("TEST_LLAMA_SERVER_URL", "http://127.0.0.1:8080")
    if not os.environ.get("TEST_LLAMA_SERVER_URL"):
        gguf = next(iter(inp.rglob(GGUF_FILE)), None)
        if gguf is None:
            from huggingface_hub import hf_hub_download
            t_d = time.time()
            gguf = Path(hf_hub_download(GGUF_REPO, GGUF_FILE, revision=GGUF_REVISION, local_dir="/tmp/gguf"))
            print(f"downloaded {GGUF_REPO}/{GGUF_FILE}@{GGUF_REVISION[:10]} ({gguf.stat().st_size/1e9:.2f} GB) in {time.time()-t_d:.0f}s", flush=True)
        import hashlib
        _h = hashlib.sha256()
        with open(gguf, "rb") as _f:
            for _blk in iter(lambda: _f.read(1 << 24), b""): _h.update(_blk)
        assert _h.hexdigest() == GGUF_SHA256, f"GGUF sha256 mismatch: {_h.hexdigest()}"
        print("GGUF sha256 verified", flush=True)
        env = dict(os.environ, LD_LIBRARY_PATH=f"{BIN.parent}:{CUDART}:" + os.environ.get("LD_LIBRARY_PATH", ""),
                   CUDA_CACHE_PATH="/tmp/nvcache", CUDA_CACHE_MAXSIZE="4294967296", CUDA_MODULE_LOADING="LAZY")
        cmd = [str(BIN), "-m", str(gguf), "--host", "127.0.0.1", "--port", "8080", "-ngl", "999",
               "-c", str(N_PARALLEL * CTX_PER_SLOT), "-np", str(N_PARALLEL), "--jinja", "--reasoning-format", "none",
               "-fa", "auto", "--seed", "0"]
        if NGPU >= 2:
            cmd += ["--split-mode", "layer"]
        print("server:", " ".join(cmd), flush=True)
        srv_log = open(WORK / f"llama_server_{TAG}.log", "w")
        SRV = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, env=env)
        import urllib.request
        for _ in range(600):
            try:
                if json.loads(urllib.request.urlopen(SERVER + "/health", timeout=5).read()).get("status") == "ok":
                    break
            except Exception:
                pass
            if SRV.poll() is not None:
                srv_log.flush(); print(open(WORK / f"llama_server_{TAG}.log").read()[-4000:]); raise SystemExit("llama-server exited")
            time.sleep(2)
        else:
            raise SystemExit("llama-server not healthy after 20 min")
        print(f"llama-server healthy at +{time.time()-T_START:.0f}s", flush=True)
        srv_log.flush(); print("".join(open(WORK / f"llama_server_{TAG}.log").read().splitlines(True)[-25:]), flush=True)
        sh("nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv")
    emb_dev = "cuda:1" if NGPU >= 2 else device
    embedder = SentenceTransformer(EMBEDDING_NAME, device=emb_dev)
    print(f"models loaded at +{time.time()-T_START:.0f}s (embedder on {emb_dev})", flush=True)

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
    # same system/user text as the Qwen run; the model's chat template (identical to deepseek-ai tokenizer_config.json) is applied server-side (--jinja)
    return (system_msg, user_msg)

def plain_content(msg: dict) -> str:
    """No reasoning channel: the whole assistant content is the answer (same as Qwen's decoded output)."""
    return (msg.get("content") or "").strip()

USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0, "empty": 0}
def _one(p, max_new_tokens):
    import urllib.request
    sys_p, usr_p = p
    body = {"messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            "temperature": 0.0, "top_k": 1, "seed": 0, "max_tokens": max_new_tokens}
    req = urllib.request.Request(SERVER + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=600).read())
            u = r.get("usage", {})
            USAGE["prompt_tokens"] += u.get("prompt_tokens", 0); USAGE["completion_tokens"] += u.get("completion_tokens", 0); USAGE["requests"] += 1
            out = plain_content(r["choices"][0]["message"])
            if not out: USAGE["empty"] += 1
            return out
        except Exception as e:
            print("request error:", repr(e)[:200], flush=True); time.sleep(5)
    return ""

def generate_batch(prompts, max_new_tokens):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=N_PARALLEL) as ex:
        return list(ex.map(lambda p: _one(p, max_new_tokens), prompts))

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

print("llama-server usage:", USAGE, flush=True)
cache.setdefault("meta", {})["server_usage_this_session"] = USAGE
cache["meta"].update({"gguf": f"{GGUF_REPO}/{GGUF_FILE}", "gguf_revision": GGUF_REVISION, "gguf_sha256": GGUF_SHA256, "llama_cpp": "b12831 prebuilt cuda-12.8"})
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
