"""devcat summary (Fable 2 04:16Z + red team): per category and pooled: Stable@1 tol0/1e-6, fill vs own GT, dense (fill > GT+.1),
box-rate (fill > .6) model vs GT, n bricks, n/GT, failure types; optional pooled McNemar vs a reference devcat run.
No chair/table-only metrics. usage: python harvest2/devcat_sum.py <run_dir> [ref_run_dir]. AI-generated (Claude Controller) 2026-12-02."""
import json, sys, math, statistics as S, collections
def load(r):
    fb = {b["object_id"]: b for b in json.load(open(f"{r}/failures.json"))["builds"]}
    dr = {x["object_id"]: x for x in json.load(open(f"{r}/drift.json"))["rows"]}
    return fb, dr
def mc(i, w):
    n = i + w
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(i, w) + 1)) / 2 ** n)
NAMES = {x["object_id"]: x["category_name"] for x in map(json.loads, open("data/devcat.jsonl"))}
run = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else None
fb, dr = load(run); R = load(ref) if ref else None
res = {}
groups = collections.defaultdict(list)
for o in fb: groups[NAMES.get(o, "?")].append(o); groups["ALL"].append(o)
for g, os_ in sorted(groups.items(), key=lambda kv: (kv[0] != "ALL", kv[0])):
    d = dict(n=len(os_))
    for t in ("0", "1e-06"):
        d[f"stable@{t}"] = round(sum(fb[o][f"stable@{t}"] for o in os_) / len(os_), 3)
        d[f"types@{t}"] = dict(collections.Counter(fb[o][f"type@{t}"] for o in os_))
        if R:
            i = sum(fb[o][f"stable@{t}"] and not R[0][o][f"stable@{t}"] for o in os_ if o in R[0])
            w = sum(R[0][o][f"stable@{t}"] and not fb[o][f"stable@{t}"] for o in os_ if o in R[0])
            d[f"mcnemar_vs_ref@{t}"] = dict(improved=i, worsened=w, p=round(mc(i, w), 4))
    rows = [dr[o] for o in os_ if o in dr]
    d["fill"] = round(S.mean(r["f"]["fill"] for r in rows), 3); d["fill_gt"] = round(S.mean(r["gt"]["fill"] for r in rows), 3)
    d["dense_rate"] = round(sum(r["f"]["fill"] > r["gt"]["fill"] + .1 for r in rows) / len(rows), 3)
    d["box_rate"] = round(sum(r["f"]["fill"] > .6 for r in rows) / len(rows), 3); d["box_rate_gt"] = round(sum(r["gt"]["fill"] > .6 for r in rows) / len(rows), 3)
    d["n_bricks_mean"] = round(S.mean(r["f"]["n"] for r in rows), 1); d["gt_n_mean"] = round(S.mean(r["gt"]["n"] for r in rows), 1)
    d["n_ratio_median"] = round(S.median(r["f"]["n"] / max(1, r["gt"]["n"]) for r in rows), 2)
    d["height_median"] = S.median(r["f"]["height"] for r in rows); d["gt_height_median"] = S.median(r["gt"]["height"] for r in rows)
    for t in ("0", "1e-06"):
        d[f"stable_not_dense@{t}"] = round(sum(fb[r["object_id"]][f"stable@{t}"] and not (r["f"]["fill"] > r["gt"]["fill"] + .1) for r in rows) / len(rows), 3)
    res[g] = d
out = f"{run}/devcat_summary.json"; json.dump(dict(run=run, ref=ref, groups=res), open(out, "w"), indent=1)
for g, d in res.items():
    print(f"{g:12s} n={d['n']:3d} S@1 {d['stable@0']:.3f}/{d['stable@1e-06']:.3f} SND {d['stable_not_dense@0']:.3f}/{d['stable_not_dense@1e-06']:.3f} "
          f"dense {d['dense_rate']:.2f} fill {d['fill']:.2f}({d['fill_gt']:.2f}) box {d['box_rate']:.2f}({d['box_rate_gt']:.2f}) "
          f"nb {d['n_bricks_mean']}({d['gt_n_mean']}) h {d['height_median']}/{d['gt_height_median']}"
          + (f" mc0 {d['mcnemar_vs_ref@0']} mc6 {d['mcnemar_vs_ref@1e-06']}" if R else ""))
