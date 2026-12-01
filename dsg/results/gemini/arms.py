"""Arm table DeepSeek vs Gemini vs AND-ensemble (AI-generated, Claude, 2026-12-01). python arms.py ds.jsonl gem.jsonl"""
import json, sys, random, statistics as st, collections, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from answer import score
from agree import spearman
Q = {x["object_id"]: x["questions"] for x in json.load(open(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/questions131.json"))}
L = lambda f: {(r["object_id"], r["arm"]): r for r in map(json.loads, open(f)) if r["parse_ok"]}
D, G = L(sys.argv[1]), L(sys.argv[2]); keys = sorted(set(D) & set(G))
y = lambda r, q: str(r["ans"].get(q, "no")).lower().startswith("y")
E = {k: score(Q[k[0]], {q["id"]: "yes" if y(D[k], q["id"]) and y(G[k], q["id"]) else "no" for q in Q[k[0]]})[0] for k in keys}
S = {"ds": {k: D[k]["score"] for k in keys}, "gem": {k: G[k]["score"] for k in keys}, "and": E}
arms = sorted({k[1] for k in keys}); M = {j: {a: st.mean(v for k, v in S[j].items() if k[1] == a) for a in arms} for j in S}
print(f"{'arm':26s} {'n':>4s} " + " ".join(f"{j:>6s}" for j in S))
for a in sorted(arms, key=lambda a: -M["ds"][a]): print(f"{a:26s} {sum(k[1]==a for k in keys):4d} " + " ".join(f"{M[j][a]:6.3f}" for j in S))
for j in ("gem", "and"): print(f"arm-level Spearman ds vs {j}: {spearman([M['ds'][a] for a in arms], [M[j][a] for a in arms]):.3f}")
def paired(j, a, b):
    ids = sorted({k[0] for k in keys if (k[0], a) in S[j] and (k[0], b) in S[j]}); d = [S[j][(i, a)] - S[j][(i, b)] for i in ids]
    if not d: return "n/a"
    m = st.mean(d); rnd = random.Random(0); n = 5000
    p = sum(abs(st.mean(x * rnd.choice((1, -1)) for x in d)) >= abs(m) for _ in range(n)) / n
    return f"{m:+.3f} (p={p:.3f}, n={len(d)})"
for a, b in [("gt", "sft"), ("sft", "prefix_ep4"), ("sft", "prefix"), ("sft", "sftsup_prefix_ep4"), ("prefix", "prefix_ep4")]:
    print(f"{a} - {b}: " + "  ".join(f"{j}={paired(j, a, b)}" for j in S))
