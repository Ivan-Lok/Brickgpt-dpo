"""Score BrickGPT builds with the exact metrics used in the BrickDPO poster (AI-generated, Claude, 2026-12-02).

usage:
  python score_builds.py --builds DIR --prompts EVAL.json [--cats devcat.jsonl] [--gurobi] [--ref REF_DIR] [--out OUT_DIR]
DIR holds generated_dataset.json (list of rows with object_id + output). Without --gurobi, stable@tol is read from
DIR/failures.json (our box labels). With --gurobi it is recomputed (needs brickgpt + a Gurobi licence).
Writes OUT_DIR/per_build.csv and OUT_DIR/summary.json and prints one line per group.
Metrics: floating (ungrounded component), stable@0 / stable@1e-06 (Gurobi, one solve, two tols), fill = voxels / bbox
volume, dense = fill > GT fill + 0.1, S&ND = stable and not dense, ceiling = height == 20, tall = height >= 18.
"""
import argparse, csv, json, math, os, re, statistics as S, sys, collections, ast
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brickrl.connectivity_guard import components, parse as cg_parse

PAT = re.compile(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)")
TOLS = ("0", "1e-06")

def parse(t): return [tuple(map(int, m.groups())) for m in PAT.finditer(t or "")]

def feats(bs):  # identical to code/dev131_drift.py feats() (fill, height, n)
    if not bs: return None
    Z = max(b[4] for b in bs) + 1; g = np.zeros((20, 20, Z), bool)
    for h, w, x, y, z in bs: g[x:x + h, y:y + w, z] = True
    xs, ys, zs = np.where(g); vol = (np.ptp(xs) + 1) * (np.ptp(ys) + 1) * (np.ptp(zs) + 1)
    return dict(n=len(bs), height=int(Z), fill=float(g.sum() / vol))

def gt_txt(e):
    if "gt_bricks" in e: return e["gt_bricks"]  # fresh_test_200 eval format (added 2026-12-10)
    m = e["messages"]; m = ast.literal_eval(m) if isinstance(m, str) else m
    return next((x["content"] for x in reversed(m) if x["role"] == "assistant"), "")

def mcnemar(i, w):
    n = i + w
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(i, w) + 1)) / 2 ** n)

def gurobi_labels(txt):
    from brickgpt.data import BrickStructure
    from brickrl.stability_tol import raw_solve, scores_at_tol
    out = {t: False for t in TOLS}
    b = cg_parse(txt)
    if not b or any(not c["grounded"] for c in components(b)): return out
    bs = BrickStructure.from_txt(txt)
    if bs.has_collisions(): return out
    raw = raw_solve(bs)
    return {t: bool(scores_at_tol(bs, raw, float(t)).max() < 1) for t in TOLS}

def score(builds, prompts, use_gurobi=False, limit=None):
    ev = {e["object_id"]: e for e in json.load(open(prompts))}
    gen = json.load(open(f"{builds}/generated_dataset.json"))
    if limit: gen = gen[:limit]
    fb = {}
    if not use_gurobi:
        fb = {b["object_id"]: b for b in json.load(open(f"{builds}/failures.json"))["builds"]}
    rows = []
    for r in gen:
        oid = r["object_id"]; e = ev.get(oid)
        if e is None: continue
        txt = r.get("output", ""); b = cg_parse(txt)
        fl = [c for c in components(b) if not c["grounded"]] if b else []
        f, gt = feats(parse(txt)), feats(parse(gt_txt(e)))
        lab = gurobi_labels(txt) if use_gurobi else {t: bool(fb[oid][f"stable@{t}"]) for t in TOLS}
        row = dict(object_id=oid, category_id=e.get("category_id"), caption=e.get("caption"),
                   n=f["n"] if f else 0, gt_n=gt["n"], height=f["height"] if f else 0, gt_height=gt["height"],
                   fill=f["fill"] if f else 0.0, gt_fill=gt["fill"], floating=bool(fl),
                   floating_bricks=sum(len(c["idx"]) for c in fl), empty=not b)
        row["dense"] = bool(f) and row["fill"] > row["gt_fill"] + 0.1
        row["ceiling"] = row["height"] >= 20; row["tall"] = row["height"] >= 18
        for t in TOLS:
            row[f"stable@{t}"] = lab[t]; row[f"snd@{t}"] = lab[t] and not row["dense"]
        rows.append(row)
    return rows

def summarize(rows, ref=None):
    n = len(rows); m = lambda k: round(sum(r[k] for r in rows) / n, 3)
    d = dict(n=n, **{f"stable@{t}": m(f"stable@{t}") for t in TOLS}, **{f"snd@{t}": m(f"snd@{t}") for t in TOLS},
             dense=m("dense"), ceiling=m("ceiling"), tall=m("tall"), floating=m("floating"),
             floating_bricks=round(S.mean(r["floating_bricks"] for r in rows), 2),
             fill=round(S.mean(r["fill"] for r in rows), 3), gt_fill=round(S.mean(r["gt_fill"] for r in rows), 3),
             n_bricks=round(S.mean(r["n"] for r in rows), 1), height_median=S.median(r["height"] for r in rows),
             gt_height_median=S.median(r["gt_height"] for r in rows))
    if ref:
        R = {r["object_id"]: r for r in ref}
        for t in TOLS:
            i = sum(r[f"stable@{t}"] and not R[r["object_id"]][f"stable@{t}"] for r in rows if r["object_id"] in R)
            w = sum(R[r["object_id"]][f"stable@{t}"] and not r[f"stable@{t}"] for r in rows if r["object_id"] in R)
            d[f"mcnemar@{t}"] = dict(improved=i, worsened=w, p=round(mcnemar(i, w), 5))
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", required=True); ap.add_argument("--prompts", required=True)
    ap.add_argument("--cats"); ap.add_argument("--ref"); ap.add_argument("--gurobi", action="store_true")
    ap.add_argument("--out"); a = ap.parse_args()
    rows = score(a.builds, a.prompts, a.gurobi)
    ref = score(a.ref, a.prompts, a.gurobi) if a.ref else None
    names = {}
    if a.cats: names = {x["object_id"]: x["category_name"] for x in map(json.loads, open(a.cats))}
    groups = collections.defaultdict(list)
    for r in rows:
        r["category"] = names.get(r["object_id"], r["category_id"]); groups["ALL"].append(r); groups[r["category"]].append(r)
    refg = collections.defaultdict(list)
    if ref:
        for r in ref: refg["ALL"].append(r); refg[names.get(r["object_id"], r["category_id"])].append(r)
    res = {g: summarize(rs, refg.get(g)) for g, rs in sorted(groups.items(), key=lambda kv: (kv[0] != "ALL", kv[0]))}
    out = a.out or a.builds; os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/summary.json", "w"), indent=1)
    with open(f"{out}/per_build.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for g, d in res.items():
        print(f"{str(g):12s} n={d['n']:3d} S@1 {d['stable@0']:.3f}/{d['stable@1e-06']:.3f} S&ND {d['snd@0']:.3f}/{d['snd@1e-06']:.3f} "
              f"dense {d['dense']:.2f} ceil {d['ceiling']:.2f} float {d['floating']:.2f} fill {d['fill']:.2f}({d['gt_fill']:.2f})"
              + (f"  mcnemar p {d['mcnemar@0']['p']}/{d['mcnemar@1e-06']['p']}" if 'mcnemar@0' in d else ""))

if __name__ == "__main__": main()
