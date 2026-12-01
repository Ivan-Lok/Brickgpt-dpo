"""DSG scoring of harvest2 whole builds with DeepSeek (AI-generated, Claude, 2026-12-01; see AI_USE_LOG.md).
Incremental: re-run any time on newer synced samples; already-scored (sample_id, prompt_version) rows (h2noe ids are prefixed 'h2noe:'; rows carry tag) are skipped.
Never touches raw harvest logs (read-only).

  python3 h2_score.py --samples <dir_or_tgz_or_jsonl> [...]  [--s3-latest] [--limit N] [--workers 24] [--dry]

Inputs : harvest2 samples_*.jsonl (cumulative syncs are fine; dedup by sample_id). --s3-latest pulls the newest
         xfer/{east,west}/*ep2s*.tgz from s3://$BRICKGPT_BUCKET. Only stop_reason=="eos" rows are scored.
Build  : full build = pool prefix_txt (harvest2/pool_new_captions.jsonl) + continuation_txt.
Format : same as dsg/answer.py variant "grid" (views.py 2x2 voxel grid, HEAD prompt, deepseek-flash thinking off, temp 0).
Qs     : DSG questions per caption from gen_questions.py prompt (deepseek-chat, temp 0), cached in results/h2/questions_h2.json.
Output : results/h2/dsg_h2_deepseek.jsonl, one row per sample_id (keys: sample_id, prefix_id, caption, model, prompt_version,
         q_version, questions, ans {Qk: yes/no}, passed {Qk: bool}, q1 (bool), score, parse_ok, tok_in/out, ...).
Spend  : results/h2/spend_ledger.jsonl, hard cap DSG_H2_CAP_USD (default 2.0). DeepSeek only."""
import argparse, glob, hashlib, io, json, os, re, sys, tarfile, tempfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(HERE)
sys.path.insert(0, HERE)
OUT_DIR = f"{HERE}/results/h2"; os.makedirs(OUT_DIR, exist_ok=True)
OUT = f"{OUT_DIR}/dsg_h2_deepseek.jsonl"; QFILE = f"{OUT_DIR}/questions_h2.json"; LEDGER = f"{OUT_DIR}/spend_ledger.jsonl"
VIEWS = os.environ.get("H2_VIEWS_DIR", "/tmp/h2_views")  # regenerable cache, not part of the deliverable
MODEL_ANS, MODEL_Q = "deepseek-flash", "deepseek-chat"
PROMPT_VERSION = "answer.py-grid-v1 (HEAD prompt, 2x2 voxel grid, seed0, thinking off, temp0)"
Q_VERSION = "gen_questions.py-v1 (deepseek-chat temp0, 3 furniture few-shots)"
CAP = float(os.environ.get("DSG_H2_CAP_USD", "2.0"))
PRICE_IN, PRICE_OUT = 0.3e-6, 1.2e-6  # same estimate as ds.py
KEY = os.environ["DEEPSEEK_API_KEY"]
U = {"in": 0, "out": 0, "calls": 0, "errors": 0}; LOCK = threading.Lock()
BASE = sum(json.loads(l).get("usd", 0) for l in open(LEDGER)) if os.path.exists(LEDGER) else 0.0
def spent(): return BASE + U["in"] * PRICE_IN + U["out"] * PRICE_OUT

def post(model, content, max_tokens, **kw):
    if spent() > CAP: return "ERROR budget_cap", {}
    body = json.dumps(dict(model=model, messages=[dict(role="user", content=content)], max_tokens=max_tokens, temperature=0, **kw)).encode()
    err = ""
    for a in range(6):
        req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=body,
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
        try:
            x = json.load(urllib.request.urlopen(req, timeout=180)); u = x.get("usage", {})
            with LOCK: U["in"] += u.get("prompt_tokens", 0); U["out"] += u.get("completion_tokens", 0); U["calls"] += 1
            return (x["choices"][0]["message"].get("content") or "").strip(), u
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read()[:150]!r}"; time.sleep(5 * (a + 1) if e.code in (429, 500, 502, 503) else 2)
        except Exception as e:
            err = str(e)[:150]; time.sleep(3 * (a + 1))
    with LOCK: U["errors"] += 1
    return "ERROR " + err, {}

# ---------------- inputs
def load_samples(paths, s3_latest):
    files = []; tmp = tempfile.mkdtemp(prefix="h2in_")
    if s3_latest == "all":  # live harvest2 sync: every samples_*.jsonl under <box>/.../harvest2/<tag>/
        import boto3
        s3 = boto3.client("s3"); bk = os.environ["BRICKGPT_BUCKET"]
        for box in ("east", "west"):
            for p in s3.get_paginator("list_objects_v2").paginate(Bucket=bk, Prefix=f"{box}/fs/home/ubuntu/brickgpt-project/harvest2/"):
                for o in p.get("Contents", []):
                    m = re.search(r"harvest2/([^/]+)/(samples_[^/]+\.jsonl)$", o["Key"])
                    if m and o["Size"] > 0:
                        d = f"{tmp}/s3/{m.group(1)}"; os.makedirs(d, exist_ok=True); loc = f"{d}/samples_{box}_{m.group(2)[8:]}"
                        s3.download_file(bk, o["Key"], loc)
        files += glob.glob(f"{tmp}/s3/*/samples_*.jsonl")
    elif s3_latest:
        import boto3
        s3 = boto3.client("s3"); bk = os.environ["BRICKGPT_BUCKET"]
        for box in ("east", "west"):
            keys = sorted(o["Key"] for p in s3.get_paginator("list_objects_v2").paginate(Bucket=bk, Prefix=f"xfer/{box}/")
                          for o in p.get("Contents", []) if "ep2s" in o["Key"] or "h2samples" in o["Key"])
            if keys:
                d = f"{tmp}/s3_{box}"; os.makedirs(d); loc = f"{d}.tgz"; s3.download_file(bk, keys[-1], loc); print("s3 latest", box, keys[-1])
                paths = list(paths) + [loc]
    for p in paths:
        if os.path.isdir(p): files += glob.glob(f"{p}/**/samples_*.jsonl", recursive=True)
        elif p.endswith((".tgz", ".tar.gz")):
            d = tempfile.mkdtemp(dir=tmp)
            with tarfile.open(p) as t: t.extractall(d, filter="data")
            files += glob.glob(f"{d}/**/samples_*.jsonl", recursive=True)
        else: files.append(p)
    seen = {}
    for f in sorted(files):
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue  # partial last line
            m = re.search(r"/s3/([^/]+)/", f); r["_tag"] = m.group(1) if m else "h2ep2"  # tgz snapshots = h2ep2
            if r["_tag"] == "h2noe": r["sample_id"] = "h2noe:" + r["sample_id"]  # same prefix ids as h2ep2 -> namespace
            seen[r["sample_id"]] = r
    return list(seen.values())

# ---------------- build text + views
pat = re.compile(r"(\d+)x(\d+) \((-?\d+),(-?\d+),(-?\d+)\)")
def render_one(args):
    sid, txt = args; dst = f"{VIEWS}/{sid}_grid.png"
    if os.path.exists(dst): return sid, True
    from PIL import Image
    from views import grid, render, VIEWS as VW
    bs = [(int(x), int(y), int(h), int(w), int(z)) for h, w, x, y, z in pat.findall(txt)]  # (x0,z0,w,d,y) as views_txt.py
    G = Image.new("RGB", (512, 512), "white")
    if bs:
        g = grid(bs); ims = [render(g, e, a) for _, e, a in VW]
        for k, im in enumerate(ims): G.paste(im.resize((256, 256)), ((k % 2) * 256, (k // 2) * 256))
    G.save(dst); return sid, bool(bs)

# ---------------- DSG
def gen_questions(caps, workers):
    import gen_questions as GQ
    Q = json.load(open(QFILE)) if os.path.exists(QFILE) else {}
    todo = [c for c in caps if c not in Q]
    def one(c):
        raw, _ = post(MODEL_Q, [{"type": "text", "text": GQ.PROMPT.replace("{CAP}", c)}], 800)
        try: qs = GQ.parse_json(raw); ok = bool(qs) and qs[0]["id"] == "Q1"
        except Exception: qs, ok = [], False
        return c, dict(questions=qs, ok=ok, q_version=Q_VERSION, raw=raw)
    with ThreadPoolExecutor(workers) as ex:
        for c, v in ex.map(one, todo):
            if v["ok"]: Q[c] = v
    json.dump(Q, open(QFILE, "w"), indent=1); return Q, len(todo)

def answer(job):
    import answer as A
    from PIL import Image
    from ds import img_part
    r, qs = job
    ims, how = [Image.open(f"{VIEWS}/{r['sample_id']}_grid.png")], "It is shown in a 2x2 grid from four viewpoints (two front corners, back, top)."
    text = A.HEAD.format(s="", v="s", how=how) + "\n".join(f'{q["id"]}: {q["q"]}' for q in qs)
    raw, u = post(MODEL_ANS, [{"type": "text", "text": text}, img_part(ims[0])], 200, thinking={"type": "disabled"})
    try: ans = {k: str(v) for k, v in A.parse_json(raw).items()}
    except Exception: ans = {}
    s, passed = A.score(qs, ans)
    return dict(sample_id=r["sample_id"], prefix_id=r["prefix_id"], uid=r.get("uid"), caption=r["caption"], model=MODEL_ANS,
                prompt_version=PROMPT_VERSION, q_version=Q_VERSION, questions=qs, ans=ans, passed=passed,
                q1=bool(passed.get("Q1", False)), score=s, parse_ok=bool(ans), raw=raw, n_q=len(qs),
                tok_in=u.get("prompt_tokens"), tok_out=u.get("completion_tokens"),
                tag=r.get("_tag"), src=dict(stop_reason=r.get("stop_reason"), stable_strict=r.get("stable_strict"), n_bricks=r.get("n_bricks"),
                         prefix_len=r.get("prefix_len"), build_sha=r["_sha"]), scored_at=time.strftime("%FT%TZ", time.gmtime()))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--samples", nargs="*", default=[]); ap.add_argument("--s3-latest", action="store_true", help="newest xfer tgz per box"); ap.add_argument("--s3-all", action="store_true", help="all harvest2/<tag>/samples_* from the live S3 sync (preferred)")
    ap.add_argument("--workers", type=int, default=24); ap.add_argument("--limit", type=int); ap.add_argument("--dry", action="store_true"); ap.add_argument("--cascade", action="store_true", help="only eos AND stable_strict samples")
    a = ap.parse_args(); os.makedirs(VIEWS, exist_ok=True)
    rows = load_samples(a.samples, "all" if a.s3_all else a.s3_latest)
    pool = {}
    for l in open(f"{B}/harvest2/pool_new_captions.jsonl"):
        d = json.loads(l); pool[d["prefix_id"]] = d["prefix_txt"]
    for f in sorted(glob.glob(f"{B}/notes/shape_cut/fvb_*.jsonl")):  # FVB cut-prefix pools (pilot, pilot2, full)
        for l in open(f):
            try: d = json.loads(l)
            except Exception: continue
            if isinstance(d, dict) and "prefix_id" in d and "prefix_txt" in d: pool.setdefault(d["prefix_id"], d["prefix_txt"])
    leak = set(open(f"{B}/notes/speedup_review/pool_leak_drop_prefix_ids.txt").read().split())
    done = set()
    if os.path.exists(OUT):
        done = {r["sample_id"] for r in map(json.loads, open(OUT)) if r["parse_ok"] and r["prompt_version"] == PROMPT_VERSION}
    miss = [r for r in rows if r["prefix_id"] not in pool]
    if miss: print("WARNING no prefix text for", len(miss), "samples, e.g.", miss[0]["sample_id"])
    eos = [r for r in rows if r.get("stop_reason") == "eos" and r["prefix_id"] in pool]
    if a.cascade: eos = [r for r in eos if r.get("stable_strict") is True]
    todo = [r for r in eos if r["sample_id"] not in done]
    if a.limit: todo = todo[:a.limit]
    print(f"samples {len(rows)} | eos {len(eos)} | already scored {len(eos) - len([r for r in eos if r['sample_id'] not in done])} | to score {len(todo)}")
    if a.dry or not todo: sys.exit(0)
    for r in todo:
        full = (pool[r["prefix_id"]] or "").strip("\n"); full = (full + "\n" if full else "") + r["continuation_txt"]
        r["_txt"] = full; r["_sha"] = hashlib.sha256(full.encode()).hexdigest()[:16]
    with Pool(4) as p: ok = dict(p.map(render_one, [(r["sample_id"], r["_txt"]) for r in todo]))
    Q, nq = gen_questions(sorted({r["caption"] for r in todo}), a.workers)
    jobs = [(r, Q[r["caption"]]["questions"]) for r in todo if r["caption"] in Q and ok.get(r["sample_id"])]
    skipped = len(todo) - len(jobs)
    n = 0
    with ThreadPoolExecutor(a.workers) as ex, open(OUT, "a") as f:
        for res in ex.map(answer, jobs):
            f.write(json.dumps(res) + "\n"); n += 1
            if n % 50 == 0: f.flush(); print(n, "/", len(jobs), f"${spent():.3f}", flush=True)
    rep = dict(tag=f"h2_score {PROMPT_VERSION}", scored=n, skipped_no_q_or_view=skipped, q_generated_for_new_captions=nq,
               **U, usd=round(U["in"] * PRICE_IN + U["out"] * PRICE_OUT, 5), t=time.strftime("%FT%TZ", time.gmtime()))
    open(LEDGER, "a").write(json.dumps(rep) + "\n"); print(json.dumps(rep), "cumulative_usd", round(spent(), 4))
