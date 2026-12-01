"""Build FRESH test set (Ivan 2026-12-01): StableText2Brick TEST split, table+chair, objects NOT in eval_dataset.json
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
tok = lambda s: set(re.findall(r"[a-z]+", s.lower()))
evc = [tok(e["caption"]) for e in ev]
def neardup(c):
    a = tok(c); return any(len(a & b) / max(1, len(a | b)) > .8 for b in evc)
def stable(s):
    try: return all(float(np.min(np.concatenate([np.ravel(x) for x in s]))) >= 0 for _ in [0]) and float(np.min(np.concatenate([np.ravel(np.asarray(list(x), dtype=float)) for x in s]))) > 0
    except Exception: return None
rng = random.Random(20261201)
tc = t[t.category_id.isin(["04379243", "03001627"])]
pool = {}
stats = dict(rows=len(tc), in_eval=0, used=0, neardup=0)
for _, r in tc.iterrows():
    o = r.object_id
    if o in eo: stats["in_eval"] += 1; continue
    if o in used: stats["used"] += 1; continue
    pool.setdefault(o, []).append(r)
out = []
for cat, n in (("04379243", 122), ("03001627", 78)):
    objs = sorted(o for o, rs in pool.items() if rs[0].category_id == cat); rng.shuffle(objs)
    for o in objs:
        if sum(x["category_id"] == cat for x in out) >= n: break
        r = rng.choice(pool[o]); caps = list(r.captions); c = rng.choice(caps)
        if neardup(c): stats["neardup"] += 1; continue
        out.append(dict(object_id=o, category_id=cat, structure_id=r.structure_id, caption=c,
                        gt_bricks=r.bricks, gt_n=r.bricks.count("\n") + (0 if r.bricks.endswith("\n") else 1)))
stats["pool_objects"] = len(pool); stats["n"] = len(out)
txt = "".join(json.dumps(x, sort_keys=True) + "\n" for x in out)
open("data/fresh_test_200.jsonl", "w").write(txt)
h = hashlib.sha256(txt.encode()).hexdigest()
open("data/fresh_test_200.sha256", "w").write(h + "  fresh_test_200.jsonl\n")
print(json.dumps(stats), h)
