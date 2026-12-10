# dev2 variant (EVALF env, ref run = argv[2] optional, labelled "ref"). Orig: ep2 vs one dev131 run: densguard + rep-layer rate (rft3.py definition: layer z == layer z-2) + table height vs GT P10-P90. AI-generated (Claude Controller) 2026-12-01.
import json, sys, math, statistics as S, numpy as np
sys.path.insert(0, "harvest2"); from dev131_drift import run_rows, parse
import os; EV = json.load(open(os.environ.get("EVALF", "data/dev2_130_eval.json"))); RUN = sys.argv[1]; REF = sys.argv[2] if len(sys.argv) > 2 else None; CAT = {"03001627": "chairs", "04379243": "tables"}
def rep(bs):
    if not bs: return float("nan")
    Z = max(b[4] for b in bs) + 1; L = [frozenset((h, w, x, y) for h, w, x, y, z in bs if z == k) for k in range(Z)]
    return float(np.mean([L[z] == L[z - 2] for z in range(2, Z)])) if Z > 2 else 0.0
def toprep(bs):
    # top zone = widest layer (argmax occupied cells, as notes/leg_fix/zone.py) and above; rep = layer z == layer z-2, both in top zone
    if not bs: return float("nan")
    Z = max(b[4] for b in bs) + 1; L = [frozenset((h, w, x, y) for h, w, x, y, z in bs if z == k) for k in range(Z)]
    cnt = []
    for k in range(Z):
        cells = set()
        for h, w, x, y, z in bs:
            if z == k: cells |= {(i, j) for i in range(x, x + h) for j in range(y, y + w)}
        cnt.append(len(cells))
    zt = int(np.argmax(cnt)); zs = [z for z in range(zt + 2, Z)]
    return float(np.mean([L[z] == L[z - 2] for z in zs])) if zs else 0.0
def mc(i, w):
    n = i + w; k = min(i, w); return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
def load(r):
    fb = {b["object_id"]: b for b in json.load(open(f"{r}/failures.json"))["builds"]}
    gen = {x["object_id"]: x for x in json.load(open(f"{r}/generated_dataset.json"))}
    out = {}
    for x in run_rows(r, EV):
        b = fb[x["object_id"]]; f, g = x["f"], x["gt"]
        out[x["object_id"]] = dict(cat=CAT[x["cat"]], s0=bool(b["stable@0"]), s6=bool(b["stable@1e-06"]), fill=f["fill"], gfill=g["fill"], dense=f["fill"] > g["fill"] + .1,
                                   h=f["height"], gh=g["height"], nr=f["n"] / g["n"], small=f["small"], rep=rep(parse(gen[x["object_id"]]["output"])),
                                   s1x1=(lambda B: sum(h * w == 1 for h, w, *_ in B) / max(1, len(B)))(parse(gen[x["object_id"]]["output"])),
                                   s2x2=(lambda B: sum(h == 2 and w == 2 for h, w, *_ in B) / max(1, len(B)))(parse(gen[x["object_id"]]["output"])), toprep=toprep(parse(gen[x["object_id"]]["output"])))
    return out
A = {"ep2": load(REF)} if REF else {}; A[RUN.split("/")[-1]] = load(RUN); E = A.get("ep2"); res = {}
for m, rows in A.items():
    res[m] = {}
    for c in ("all", "chairs", "tables"):
        ids = [o for o, v in rows.items() if c == "all" or v["cat"] == c]; R = [rows[o] for o in ids]; n = len(R)
        gh = sorted(v["gh"] for v in R); p10, p90 = gh[n // 10], gh[(9 * n) // 10]
        d = dict(n=n, fill=S.mean(v["fill"] for v in R), fill_gt=S.mean(v["gfill"] for v in R), dense_rate=sum(v["dense"] for v in R) / n,
                 rep_layer_rate=float(np.nanmean([v["rep"] for v in R])), top_zone_rep_rate=float(np.nanmean([v["toprep"] for v in R])), n_ratio_mean=S.mean(v["nr"] for v in R), n_ratio_median=S.median(v["nr"] for v in R),
                 small=S.mean(v["small"] for v in R), share_1x1=S.mean(v["s1x1"] for v in R), share_2x2=S.mean(v["s2x2"] for v in R), height_median=S.median(v["h"] for v in R), gt_height_median=S.median(gh),
                 height_outside_gt_p10_p90=sum(not (p10 <= v["h"] <= p90) for v in R) / n)
        nd = [v for v in R if not v["dense"]]; d["n_not_dense"] = len(nd)
        for t, k in (("0", "s0"), ("1e-06", "s6")):
            d[f"a_stable@{t}"] = sum(v[k] for v in R) / n
            d[f"b_stable_not_dense@{t}"] = sum(v[k] and not v["dense"] for v in R) / n
            d[f"c_stable_within_not_dense@{t}"] = sum(v[k] for v in nd) / len(nd) if nd else None
            if m != "ep2" and E:
                for lab, ok in (("a", lambda M, o: M[o][k]), ("b", lambda M, o: M[o][k] and not M[o]["dense"])):
                    i = sum(ok(rows, o) and not ok(E, o) for o in ids); w = sum(ok(E, o) and not ok(rows, o) for o in ids)
                    d[f"{lab}_mcnemar_vs_ep2@{t}"] = dict(improved=i, worsened=w, p=mc(i, w))
        if m != "ep2" and E: d["armfail_top_zone_rep_gt_ep2_plus_.05"] = None  # filled below
        res[m][c] = d
for m in res:
    if m != "ep2" and E:
        for c in res[m]: res[m][c]["armfail_top_zone_rep_gt_ep2_plus_.05"] = res[m][c]["top_zone_rep_rate"] > res["ep2"][c]["top_zone_rep_rate"] + .05
json.dump(res, open(f"{RUN}/densguard_dev2.json", "w"), indent=1)
import csv
with open(f"{RUN}/per_sample_{RUN.split('/')[-1]}.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["object_id", "category", "stable_tol0", "stable_tol1e6", "fill", "gt_fill", "dense", "height", "gt_height", "n_ratio", "small", "rep_layer", "top_zone_rep"])
    for e in EV:
        v = A[RUN.split("/")[-1]][e["object_id"]]; w.writerow([e["object_id"], v["cat"], v["s0"], v["s6"], round(v["fill"], 4), round(v["gfill"], 4), v["dense"], v["h"], v["gh"], round(v["nr"], 4), round(v["small"], 4), round(v["rep"], 4), round(v["toprep"], 4)])
for m in res:
    for c, d in res[m].items(): print(m, c, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}))
