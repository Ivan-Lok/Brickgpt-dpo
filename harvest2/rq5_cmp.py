import json, sys
def load(f):
    R = {}
    for l in open(f):
        r = json.loads(l); R[r["uid"]] = r
    return R
a, b = load(sys.argv[1]), load(sys.argv[2])
def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if not any(s in k.lower() for s in ("time", "sec", "wall", "host", "worker", "sampler", "fast", "pid", "date"))}
    if isinstance(o, list): return [strip(v) for v in o]
    return o
same = [u for u in a if u in b and strip(a[u]) == strip(b[u])]
print(f"replay match {len(same)}/{len(set(a) & set(b))}")
sys.exit(0 if len(same) == len(set(a) & set(b)) and same else 1)
