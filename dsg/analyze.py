import json, collections, statistics as st, sys, math, glob
R = [json.loads(l) for l in open(sys.argv[1])]
Q = {x["object_id"]: x for x in json.load(open("questions131.json"))}
clip = {}
for f in glob.glob("pb_*.jsonl"):
    for r in map(json.loads, open(f)): clip[(r["object_id"], "gt" if r["model"] == "GT" else r["model"])] = r
def boot(xs, n=2000):
    import random; rnd = random.Random(0); m = [st.mean(rnd.choices(xs, k=len(xs))) for _ in range(n)]; m.sort(); return m[50], m[1950]
arms = collections.defaultdict(list)
for r in R: arms[r["arm"]].append(r)
print("arm, n, DSG mean [95%CI], Q1 object pass, part, count, shape, relation, size | CLIP-text mean")
for arm, rs in sorted(arms.items(), key=lambda kv: -st.mean(r["score"] for r in kv[1])):
    s = [r["score"] for r in rs]; lo, hi = boot(s)
    bytype = collections.defaultdict(list)
    for r in rs:
        for q in Q[r["object_id"]]["questions"]: bytype[q["type"]].append(r["passed"].get(q["id"], False))
    cl = [clip[(r["object_id"], arm)]["clip_text"] for r in rs if (r["object_id"], arm) in clip and clip[(r["object_id"], arm)]["clip_text"] is not None]
    print(f"{arm:24s} {len(rs):3d} {st.mean(s):.3f} [{lo:.3f},{hi:.3f}] " + " ".join(f"{t}={st.mean(bytype[t]):.2f}" for t in ["object","part","count","shape","relation","size"]) + (f" | clip={st.mean(cl):.4f} (n={len(cl)})" if cl else ""))
print("parse_ok", sum(r["parse_ok"] for r in R), "/", len(R))
