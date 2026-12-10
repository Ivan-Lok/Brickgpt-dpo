"""Fresh sealed test (fresh_test_200) Table 1 rows. AI-generated (Claude), 2026-12-10.
usage: python make_final_test_table.py --prompts fresh_test_200_eval.json --out DIR sft=DIR ep2=DIR ep4=DIR ld72=DIR
Each DIR holds generated_dataset.json + failures.json (Gurobi labels tol 0 and 1e-6 from brickrl.classify_failures).
Metrics are score_builds.py (same as results/final_measurements). Adds Wilson 95% CI and exact McNemar (two-sided binomial),
Holm over the 2 pre-registered primary tests (LD-72 vs SFT, tol 0 and 1e-6)."""
import argparse, json, math, os, sys, csv, statistics as S
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_builds import score, mcnemar, TOLS

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

ap = argparse.ArgumentParser(); ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
ap.add_argument("runs", nargs="+"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
R = {}
for x in a.runs:
    k, d = x.split("=", 1); R[k] = {r["object_id"]: r for r in score(d, a.prompts)}
ids = sorted(set.intersection(*[set(v) for v in R.values()])); n = len(ids)
tab, lines = {}, []
gt_n = S.mean(R[next(iter(R))][o]["gt_n"] for o in ids); gt_h = S.median(R[next(iter(R))][o]["gt_height"] for o in ids)
for k, rr in R.items():
    rows = [rr[o] for o in ids]; d = dict(n=n)
    for t in TOLS:
        s = sum(r[f"stable@{t}"] for r in rows); lo, hi = wilson(s, n)
        d[f"stable@{t}"] = dict(k=s, p=round(s / n, 3), ci95=[round(lo, 3), round(hi, 3)])
        d[f"snd@{t}"] = round(sum(r[f"snd@{t}"] for r in rows) / n, 3)
    for m in ("dense", "floating", "ceiling", "empty"): d[m] = round(sum(r[m] for r in rows) / n, 3)
    d["fill"] = round(S.mean(r["fill"] for r in rows), 3); d["gt_fill"] = round(S.mean(r["gt_fill"] for r in rows), 3)
    d["n_bricks_mean"] = round(S.mean(r["n"] for r in rows), 1); d["n_bricks_median"] = S.median(r["n"] for r in rows)
    d["gt_n_bricks_mean"] = round(gt_n, 1); d["height_median"] = S.median(r["height"] for r in rows); d["gt_height_median"] = gt_h
    tab[k] = d
def mc(a_, b_, t):
    i = sum(R[a_][o][f"stable@{t}"] and not R[b_][o][f"stable@{t}"] for o in ids)
    w = sum(R[b_][o][f"stable@{t}"] and not R[a_][o][f"stable@{t}"] for o in ids)
    return dict(a_only=i, b_only=w, p=mcnemar(i, w))
comps = {}
if "ld72" in R:
    for b in [k for k in R if k != "ld72"]:
        for t in TOLS: comps[f"ld72_vs_{b}@{t}"] = mc("ld72", b, t)
    prim = [f"ld72_vs_sft@{t}" for t in TOLS if f"ld72_vs_sft@{t}" in comps]
    ps = sorted(prim, key=lambda c: comps[c]["p"]); m = len(ps); run = 0
    for j, c in enumerate(ps): run = max(run, min(1, (m - j) * comps[c]["p"])); comps[c]["p_holm"] = run
# per-category stable rates
cats = sorted({R[next(iter(R))][o]["category_id"] for o in ids}, key=str)
percat = {str(c): {k: dict(n=len([o for o in ids if R[k][o]["category_id"] == c]),
          **{f"stable@{t}": round(S.mean(R[k][o][f"stable@{t}"] for o in ids if R[k][o]["category_id"] == c), 3) for t in TOLS}) for k in R} for c in cats}
json.dump(dict(n=n, models=tab, mcnemar=comps, per_category=percat), open(f"{a.out}/summary.json", "w"), indent=1)
with open(f"{a.out}/per_build.csv", "w", newline="") as fh:
    keys = list(next(iter(R.values()))[ids[0]].keys()); w = csv.writer(fh); w.writerow(["model"] + keys)
    for k, rr in R.items():
        for o in ids: w.writerow([k] + [rr[o][x] for x in keys])
L = ["| Model | Stable@1 tol0 [95% CI] | Stable@1 tol1e-6 [95% CI] | S&ND tol0 / 1e-6 | Dense | Floating | #bricks mean (median) | Height median |",
     "|---|---|---|---|---|---|---|---|"]
for k, d in tab.items():
    f = lambda t: f"{d[f'stable@{t}']['p']:.3f} [{d[f'stable@{t}']['ci95'][0]:.3f}, {d[f'stable@{t}']['ci95'][1]:.3f}]"
    L.append(f"| {k} | {f('0')} | {f('1e-06')} | {d['snd@0']:.3f} / {d['snd@1e-06']:.3f} | {d['dense']:.3f} | {d['floating']:.3f} | {d['n_bricks_mean']} ({d['n_bricks_median']}) | {d['height_median']} |")
L.append(f"| GT | – | – | – | – | – | {tab[k]['gt_n_bricks_mean']} | {tab[k]['gt_height_median']} |")
L += ["", "| Comparison | tol | LD-72-only stable | other-only stable | exact McNemar p | Holm p |", "|---|---|---|---|---|---|"]
for c, v in comps.items():
    nm, t = c.split("@"); L.append(f"| {nm} | {t} | {v['a_only']} | {v['b_only']} | {v['p']:.3g} | {v.get('p_holm', float('nan')):.3g} |".replace("| nan |", "| – |"))
open(f"{a.out}/table.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
