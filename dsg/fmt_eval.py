import json, collections, statistics as st
def load(f): return {(r["object_id"], r["arm"]): r for r in map(json.loads, open(f))}
for v in ["cycles", "grid", "sep", "both"]:
    a, b = load(f"fmt_{v}_s0.jsonl"), load(f"fmt_{v}_s1.jsonl")
    agree = []; sagree = []
    for k in a:
        ya = {q: a[k]["ans"].get(q, "no").lower().startswith("y") for q in a[k]["passed"]}
        yb = {q: b[k]["ans"].get(q, "no").lower().startswith("y") for q in a[k]["passed"]}
        agree += [ya[q] == yb[q] for q in ya]
        sagree.append(abs(a[k]["score"] - b[k]["score"]))
    parse = sum(r["parse_ok"] for r in a.values()) / len(a)
    arms = collections.defaultdict(list)
    for k in a: arms[k[1]].append((a[k]["score"] + b[k]["score"]) / 2)
    q1 = {arm: st.mean(a[k]["passed"]["Q1"] for k in a if k[1] == arm) for arm in arms}
    tok = st.mean(r["tok_in"] for r in a.values())
    print(f"{v:7s} parse={parse:.2f} q_agree={st.mean(agree):.3f} |dscore|={st.mean(sagree):.3f} tok_in={tok:.0f} "
          + " ".join(f"{arm}={st.mean(s):.3f}(Q1 {q1[arm]:.2f})" for arm, s in arms.items()))
