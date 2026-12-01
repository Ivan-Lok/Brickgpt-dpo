"""noE vs ep2 paired check: build views + per-sample question file (AI-generated, Claude, 2026-12-01)."""
import json, glob, sys, os
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from views_txt import make
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load(pattern):
    d = {}
    for f in sorted(glob.glob(pattern)):
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            d.setdefault(r["sample_id"], r)
    return d
if __name__ == "__main__":
    arm, pattern, qfile = sys.argv[1], sys.argv[2], sys.argv[3]
    Q = {x["object_id"]: x for x in json.load(open(qfile))}
    pool = {json.loads(l)["prefix_id"]: json.loads(l) for l in open(f"{R}/pool_all.jsonl")}
    out = []
    if arm == "gt":
        jobs = [(p, pool[p]["gt_bricks"], f"{R}/views/gt") for p in Q]
        out = [dict(Q[p], object_id=p) for p in Q]
    else:
        S = load(pattern)
        S = {k: v for k, v in S.items() if v["prefix_id"] in Q}
        jobs = [(k, v["continuation_txt"], f"{R}/views/{arm}") for k, v in S.items()]
        out = [dict(Q[v["prefix_id"]], object_id=k, prefix_id=v["prefix_id"]) for k, v in S.items()]
    os.makedirs(f"{R}/views/{arm}", exist_ok=True)
    with Pool(8) as p: p.starmap(make, jobs)
    json.dump(out, open(f"{R}/q_{arm}.json", "w"))
    print(arm, len(out))
