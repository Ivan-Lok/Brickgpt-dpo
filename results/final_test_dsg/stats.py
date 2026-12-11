"""Final-test DSG stats (AI-generated, Claude, 2026-12-10). Protocol: PROTOCOL.md. python3 stats.py <dir with raw/ and stability/>"""
import json, sys, os, numpy as np
from math import comb
D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ARMS = ["sft", "ep2", "ep4", "ld72", "gt"]; NAME = dict(sft="SFT (BrickGPT)", ep2="DPO ep2", ep4="DPO-72 (ep4)", ld72="LD-DPO-72", gt="GT bricks")
JUDGES = {"DS": "raw/deepseek_grid_s0.jsonl", "Gem": "raw/gemini_grid_medium_s0.jsonl"}
def load(f):
    S, bad = {}, {}
    for r in map(json.loads, open(f"{D}/{f}")):
        a = r["arm"].replace("ft_", ""); S.setdefault(a, {})[r["object_id"]] = r["score"]
        if not r["parse_ok"]: bad[a] = bad.get(a, 0) + 1
    return S, bad
stab = {a: {b["object_id"]: b for b in json.load(open(f"{D}/stability/{a}_failures.json"))["builds"]} for a in ARMS if a != "gt"}
ids = sorted(stab["sft"]); rng = np.random.default_rng(0)
def boot(x, n=10000):
    x = np.asarray(x, float); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1); return np.percentile(m, [2.5, 97.5])
def signflip(d, n=100000):
    d = np.asarray(d, float); obs = abs(d.mean()); s = rng.choice([-1, 1], (n, len(d)))
    return (np.sum(np.abs((s * d).mean(1)) >= obs - 1e-12) + 1) / (n + 1)
def mcnemar(a, b):  # exact two-sided on discordant pairs
    n10 = int(np.sum(a & ~b)); n01 = int(np.sum(~a & b)); n = n10 + n01; k = min(n10, n01)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n); return n10, n01, p
out, L = {}, []
for J, f in JUDGES.items():
    S, bad = load(f); out[J] = {}
    L.append(f"\n## Judge {J}  (parse failures kept as scored: {bad or 0})\n")
    L.append("| model | DSG mean [95% CI] | diff vs SFT | sign-flip p | Stable@1 tol0 | stable&faithful [CI] | McNemar vs SFT (b/c, p) |")
    L.append("|---|---|---|---|---|---|---|")
    for a in ARMS:
        x = np.array([S[a][i] for i in ids]); lo, hi = boot(x); r = dict(mean=x.mean(), ci=[lo, hi], n=len(x))
        row = f"| {NAME[a]} | {x.mean():.3f} [{lo:.3f}, {hi:.3f}] |"
        if a != "sft":
            d = x - np.array([S["sft"][i] for i in ids]); p = signflip(d); r.update(diff=d.mean(), p=p); row += f" {d.mean():+.3f} | {p:.2g} |"
        else: row += " – | – |"
        if a != "gt":
            st = np.array([stab[a][i]["stable@0"] for i in ids]); sf = st & (x >= 0.8); lo2, hi2 = boot(sf)
            r.update(stable0=st.mean(), sf=sf.mean(), sf_ci=[lo2, hi2]); row += f" {st.mean():.3f} | {sf.mean():.3f} [{lo2:.3f}, {hi2:.3f}] |"
            if a != "sft":
                sf0 = np.array([stab["sft"][i]["stable@0"] for i in ids]) & (np.array([S["sft"][i] for i in ids]) >= 0.8)
                b, c, p = mcnemar(sf, sf0); r.update(mcnemar=[b, c, p]); row += f" {b}/{c}, p={p:.2g} |"
            else: row += " – |"
        else: row += " – | – | – |"
        out[J][a] = r; L.append(row)
    # LD-72 vs ep4 McNemar on stable&faithful
    sfa = {a: np.array([stab[a][i]["stable@0"] for i in ids]) & (np.array([S[a][i] for i in ids]) >= 0.8) for a in ["ep4", "ld72"]}
    b, c, p = mcnemar(sfa["ld72"], sfa["ep4"]); out[J]["ld72_vs_ep4_sf_mcnemar"] = [b, c, p]
    dd = np.array([S["ld72"][i] - S["ep4"][i] for i in ids]); pe = signflip(dd); out[J]["ld72_vs_ep4_dsg"] = [dd.mean(), pe]
    L.append(f"\nLD-72 vs DPO-72: DSG diff {dd.mean():+.3f} (sign-flip p={pe:.2g}); stable&faithful McNemar {b}/{c}, p={p:.2g}")
    # subsets by LD-72 stability
    for lab, keep in [("LD-72-stable", True), ("LD-72-unstable", False)]:
        sub = [i for i in ids if stab["ld72"][i]["stable@0"] == keep]
        xs = np.array([S["sft"][i] for i in sub]); xl = np.array([S["ld72"][i] for i in sub]); p = signflip(xl - xs)
        out[J][lab] = dict(n=len(sub), sft=xs.mean(), ld72=xl.mean(), p=p)
        L.append(f"{lab} prompts (n={len(sub)}): SFT {xs.mean():.3f} vs LD-72 {xl.mean():.3f} (diff {xl.mean()-xs.mean():+.3f}, sign-flip p={p:.2g})")
    sub = [i for i in ids if stab["ld72"][i]["stable@0"] and stab["sft"][i]["stable@0"]]
    if sub:
        xs = np.array([S["sft"][i] for i in sub]); xl = np.array([S["ld72"][i] for i in sub])
        L.append(f"Both-stable prompts (n={len(sub)}): SFT {xs.mean():.3f} vs LD-72 {xl.mean():.3f} (sign-flip p={signflip(xl-xs):.2g})")
    # per category
    for cat, nm in [("04379243", "table"), ("03001627", "chair")]:
        sub = [i for i in ids if stab["sft"][i]["category_id"] == cat]
        L.append(f"{nm} (n={len(sub)}): " + ", ".join(f"{a} {np.mean([S[a][i] for i in sub]):.3f}" for a in ARMS))
json.dump(out, open(f"{D}/summary.json", "w"), indent=1, default=float)
open(f"{D}/RESULTS.md", "w").write("# Final test (fresh_test_200) DSG results\nProtocol: PROTOCOL.md. stable&faithful = stable@0 and DSG>=0.8. McNemar b/c = model-only / SFT-only.\n" + "\n".join(L) + "\n")
print("\n".join(L))
