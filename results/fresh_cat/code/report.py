# fresh_cat report: Wilson CIs, exact McNemar, per-category. AI-generated (Claude) 2026-12-10.
import json, sys, math, collections
sys.path.insert(0, sys.argv[1]); from score_builds import score, summarize, mcnemar
P, LD, SFT, CATS, OUT = sys.argv[2:7]
names = {x["object_id"]: x["category_name"] for x in map(json.loads, open(CATS))}
def wil(k, n, z=1.959964):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d; return (round(c-h,3), round(c+h,3))
R = {m: score(d, P) for m, d in (("sft", SFT), ("ld72", LD))}
L = []; res = {}
for m, rows in R.items():
    s = summarize(rows, R["sft"] if m == "ld72" else None); n = s["n"]
    for t in ("0", "1e-06"): s[f"wilson@{t}"] = wil(sum(r[f"stable@{t}"] for r in rows), n)
    res[m] = s
    L.append(f"{m:5s} n={n} Stable@1 tol0 {s['stable@0']:.3f} {s['wilson@0']} / 1e-6 {s['stable@1e-06']:.3f} {s['wilson@1e-06']} | "
             f"S&ND {s['snd@0']:.3f}/{s['snd@1e-06']:.3f} | dense {s['dense']:.3f} | floating {s['floating']:.3f} | bricks {s['n_bricks']} | "
             f"fill {s['fill']}(GT {s['gt_fill']}) | height med {s['height_median']} (GT {s['gt_height_median']}) ceil {s['ceiling']}")
for t in ("0", "1e-06"):
    m = res["ld72"][f"mcnemar@{t}"]; m["p_exact"] = mcnemar(m["improved"], m["worsened"])
    L.append(f"McNemar LD-72 vs SFT tol {t}: LD-only {m['improved']} / SFT-only {m['worsened']}, exact p={m['p_exact']:.3g}")
cat = collections.defaultdict(dict)
for m, rows in R.items():
    for r in rows:
        c = names[r["object_id"]]; d = cat[c].setdefault(m, [0, 0, 0, 0]); d[0] += r["stable@0"]; d[1] += r["stable@1e-06"]; d[2] += 1; d[3] += r["dense"]
L.append("per-category stable count tol0 / 1e-6 (SFT -> LD-72), n; dense SFT->LD")
for c in sorted(cat):
    a, b = cat[c]["sft"], cat[c]["ld72"]; L.append(f"  {c:10s} n={a[2]:2d}  {a[0]}/{a[1]} -> {b[0]}/{b[1]}   dense {a[3]}->{b[3]}")
res["per_category"] = cat
json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1); open(f"{OUT}/REPORT.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
import csv
with open(f"{OUT}/per_build.csv", "w", newline="") as fh:
    rows = [dict(model=m, category=names[r["object_id"]], **r) for m, rs in R.items() for r in rs]
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
