"""dev2 (Fable 2/Ivan 2026-12-01 20:46Z): copy of make_fresh_test.py with ONLY: +exclude fresh_test_200 object_ids and pool_new_captions uids, near-dup also vs fresh_test_200 captions, seed 20261202, n=130 (80 tables/50 chairs). Also writes an eval-format json (messages like eval_dataset) for run_baseline. AI-generated (Claude Controller).
Original doc: Build FRESH test set (Ivan 2026-12-01): StableText2Brick TEST split, table+chair, objects NOT in eval_dataset.json
(250 BrickGPT eval prompts incl. our 131) and not in any of our data/*.jsonl captions; near-dup caption filter vs eval;
1 structure + 1 caption per object; stratified table 61% / chair 39% (= 131 ratio); seed 20261201; n=200."""
import pandas as pd, json, glob, random, re, hashlib, ast, numpy as np
t = pd.read_parquet(glob.glob("/home/ubuntu/hf_cache/hub/datasets--AvaLovelace--StableText2Brick/snapshots/*/data/test-*.parquet")[0])
ev = json.load(open("data/eval_dataset.json")); eo = {e["object_id"] for e in ev}
used = set()
for f in glob.glob("data/*.jsonl"):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        for k in ("uid", "object_id"):
            if k in r: used.add(r[k])
fresh = [json.loads(l) for l in open("data/fresh_test_200.jsonl")]
used |= {r["object_id"] for r in fresh}
for l in open("data/pool_new_captions.jsonl"):
    try: r = json.loads(l)
    except Exception: continue
    for k in ("uid", "object_id"):
        if k in r: used.add(r[k])
tok = lambda s: set(re.findall(r"[a-z]+", s.lower()))
evc = [tok(e["caption"]) for e in ev] + [tok(r["caption"]) for r in fresh]
def neardup(c):
    a = tok(c); return any(len(a & b) / max(1, len(a | b)) > .8 for b in evc)
def stable(s):
    try: return all(float(np.min(np.concatenate([np.ravel(x) for x in s]))) >= 0 for _ in [0]) and float(np.min(np.concatenate([np.ravel(np.asarray(list(x), dtype=float)) for x in s]))) > 0
    except Exception: return None
rng = random.Random(20261202)
tc = t[t.category_id.isin(["04379243", "03001627"])]
pool = {}
stats = dict(rows=len(tc), in_eval=0, used=0, neardup=0)
for _, r in tc.iterrows():
    o = r.object_id
    if o in eo: stats["in_eval"] += 1; continue
    if o in used: stats["used"] += 1; continue
    pool.setdefault(o, []).append(r)
out = []
for cat, n in (("04379243", 80), ("03001627", 50)):
    objs = sorted(o for o, rs in pool.items() if rs[0].category_id == cat); rng.shuffle(objs)
    for o in objs:
        if sum(x["category_id"] == cat for x in out) >= n: break
        r = rng.choice(pool[o]); caps = list(r.captions); c = rng.choice(caps)
        if neardup(c): stats["neardup"] += 1; continue
        out.append(dict(object_id=o, category_id=cat, structure_id=r.structure_id, caption=c,
                        gt_bricks=r.bricks, gt_n=r.bricks.count("\n") + (0 if r.bricks.endswith("\n") else 1)))
stats["pool_objects"] = len(pool); stats["n"] = len(out)
stats["n_tables"] = sum(x["category_id"] == "04379243" for x in out); stats["n_chairs"] = sum(x["category_id"] == "03001627" for x in out)
if stats["n_tables"] < 80 or stats["n_chairs"] < 50: print("SHORT", json.dumps(stats)); raise SystemExit(3)
txt = "".join(json.dumps(x, sort_keys=True) + "\n" for x in out)
open("data/dev2_130.jsonl", "w").write(txt)
h = hashlib.sha256(txt.encode()).hexdigest()
open("data/dev2_130.sha256", "w").write(h + "  dev2_130.jsonl\n")
P = ev[0]["messages"]; P = ast.literal_eval(P) if isinstance(P, str) else P
sysm = P[0]["content"]; um = P[1]["content"]; pre = um[: um.index("### Input:\n") + len("### Input:\n")]
evj = [dict(design_name=f"dev2_{i}", category_id=x["category_id"], object_id=x["object_id"], caption=x["caption"], is_stable=True,
            messages=[dict(role="system", content=sysm), dict(role="user", content=pre + x["caption"]), dict(role="assistant", content=x["gt_bricks"])])
       for i, x in enumerate(out)]
json.dump(evj, open("data/dev2_130_eval.json", "w"))
print(json.dumps(stats), h)
