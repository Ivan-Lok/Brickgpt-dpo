"""Agreement stats between DSG judge runs (AI-generated, Claude, 2026-12-01). python agree.py A.jsonl B.jsonl [labelA labelB]"""
import json, sys, statistics as st, collections
def load(f): return {(r["object_id"], r["arm"]): r for r in map(json.loads, open(f)) if r["parse_ok"]}
def yes(v): return str(v).strip().lower().startswith("y")
def spearman(x, y):
    def rk(v): o = sorted(range(len(v)), key=lambda i: v[i]); r = [0]*len(v); i = 0
    # average ranks
    def ranks(v):
        s = sorted((x, i) for i, x in enumerate(v)); r = [0.0]*len(v); i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j+1][0] == s[i][0]: j += 1
            for k in range(i, j+1): r[s[k][1]] = (i + j) / 2
            i = j + 1
        return r
    a, b = ranks(x), ranks(y); ma, mb = st.mean(a), st.mean(b)
    num = sum((p-ma)*(q-mb) for p, q in zip(a, b)); den = (sum((p-ma)**2 for p in a) * sum((q-mb)**2 for q in b)) ** .5
    return num / den if den else float("nan")
def kappa(pairs):
    n = len(pairs); po = sum(a == b for a, b in pairs) / n; pa = sum(a for a, _ in pairs) / n; pb = sum(b for _, b in pairs) / n
    pe = pa*pb + (1-pa)*(1-pb); return po, (po - pe) / (1 - pe) if pe < 1 else float("nan"), pa, pb
def compare(A, B, qtype=None):
    keys = sorted(set(A) & set(B)); pairs = []; bytype = collections.defaultdict(list); sa, sb = [], []
    for k in keys:
        a, b = A[k], B[k]; sa.append(a["score"]); sb.append(b["score"])
        for q in a["passed"]:
            if q in b["ans"] or q in a["ans"]:
                p = (yes(a["ans"].get(q, "no")), yes(b["ans"].get(q, "no"))); pairs.append(p)
                if qtype: bytype[qtype.get((k[0], q), "?")].append(p)
    po, kap, pa, pb = kappa(pairs)
    exact = st.mean(abs(x - y) < 1e-9 for x, y in zip(sa, sb))
    out = dict(n_builds=len(keys), n_q=len(pairs), q_agree=round(po, 3), q_kappa=round(kap, 3), yes_rate=(round(pa, 3), round(pb, 3)),
               build_score_exact=round(exact, 3), build_MAE=round(st.mean(abs(x-y) for x, y in zip(sa, sb)), 3),
               build_spearman=round(spearman(sa, sb), 3), mean_score=(round(st.mean(sa), 3), round(st.mean(sb), 3)))
    if qtype: out["by_type"] = {t: dict(n=len(v), agree=round(kappa(v)[0], 3), kappa=round(kappa(v)[1], 3), yesA=round(kappa(v)[2], 2), yesB=round(kappa(v)[3], 2)) for t, v in sorted(bytype.items())}
    return out
if __name__ == "__main__":
    Q = {(x["object_id"], q["id"]): q["type"] for x in json.load(open(__file__.rsplit("/", 2)[0] + "/questions131.json")) for q in x["questions"]}
    print(json.dumps(compare(load(sys.argv[1]), load(sys.argv[2]), Q), indent=1))
