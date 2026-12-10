"""DSG split by stability, SFT vs LD-DPO-72 on dev131 (AI-generated, Claude, 2026-12-10).
Input: Brickgpt-dpo PR #2 results/final_measurements/per_caption.csv. Run: python3 -I dsg_by_stability.py per_caption.csv"""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]); d["st"] = d.stable0 == 1
S, L, G = (d[d.model == m].set_index("object_id") for m in ("SFT", "LD-DPO 72", "GT"))
rng = np.random.default_rng(0)
def signflip(a, n=20000):
    a = np.asarray(a); s = rng.choice([-1, 1], size=(n, len(a)))
    return a.mean(), (np.abs((s * a).mean(1)) >= abs(a.mean()) - 1e-12).mean()
for m in ["SFT", "DPO ep2", "DPO ep4", "LD-DPO 36", "LD-DPO 72"]:
    x = d[d.model == m]
    for st in (True, False):
        y = x[x.st == st]; print(f"{m:10s} stable={st!s:5s} n={len(y):3d} DS {y.dsg_ds.mean():.3f} Gem {y.dsg_gem.mean():.3f}")
    print(f"{m:10s} stable & DS>=.8 {(x.st & (x.dsg_ds >= .8)).mean():.3f}  stable & Gem>=.8 {(x.st & (x.dsg_gem >= .8)).mean():.3f}")
for name, idx in [("LD-72 stable", L.index[L.st]), ("LD-72 unstable", L.index[~L.st]), ("both stable", L.index[L.st & S.loc[L.index].st])]:
    for j in ("dsg_ds", "dsg_gem", "dsg_ds_q1"):
        o, p = signflip((L.loc[idx, j] - S.loc[idx, j]).dropna().values)
        print(f"{name:15s} n={len(idx):3d} {j:9s} LD {L.loc[idx, j].mean():.3f} SFT {S.loc[idx, j].mean():.3f} GT {G.loc[idx, j].mean():.3f} diff {o:+.3f} p={p:.4f}")
