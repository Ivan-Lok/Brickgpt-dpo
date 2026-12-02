"""T2 fill/size-controlled Stable@1 for poster arms (reuses fillctl.py fits; AI-generated, Claude 2026-12-02).
F: logit P(stable) = arm + fill + caption FE, evaluated at GT mean fill. S: + log(#bricks) + mean brick area at GT means.
95% CI / p vs reference = caption-cluster bootstrap (B=500). Reference: ep2 on dev131, SFT on devcat."""
import json
import numpy as np, pandas as pd
import fillctl as FC

def frame(rows_by_arm, prompts):
    ev = {e["object_id"]: e for e in json.load(open(prompts))}
    out = []
    for arm, rows in rows_by_arm.items():
        gen = {r["object_id"]: r for r in rows}
        for o, r in gen.items():
            out.append(dict(arm=arm, oid=o, table=int(ev[o]["category_id"] == "04379243"), s0=int(bool(r["stable@0"])), s6=int(bool(r["stable@1e-06"])),
                            dense=int(r["dense"]), **{f"gt_{k}": v for k, v in FC.feats(FC.gt_txt(ev[o])).items()}, **r["_f"]))
    return pd.DataFrame(out)

def run(R, LAB, ARMS, P, B=500):
    import make_poster as MP
    lbl = {a[0]: a[1] for a in ARMS}; loss = {a[0]: a[2] for a in ARMS}
    md = ["# T2 Fill/size-controlled Stable@1\n", __doc__.split("\n", 1)[1], "Raw = observed. Only arms with Gurobi labels. M2-72 added automatically once labels land.\n"]
    for ds, ref in (("dev131", "ep2"), ("devcat", "sft")):
        arms = [a[0] for a in ARMS if R[ds][a[0]] is not None and LAB[ds][a[0]]]
        gens = {a[0]: {r["object_id"]: r for r in json.load(open(f"{(a[6] if ds == 'dev131' else a[7])}/generated_dataset.json"))} for a in ARMS if a[0] in arms}
        rb = {}
        for k in arms:
            rb[k] = [{**r, "_f": FC.feats(gens[k][r["object_id"]].get("output"))} for r in R[ds][k]]
        # internal rename: fillctl compares against arm named "ep2"
        ren = {k: k for k in arms}
        if ref != "ep2": ren = {k: ("ep2" if k == ref else k) for k in arms}
        df = frame({ren[k]: v for k, v in rb.items()}, MP.PROMPTS[ds])
        FC.ORDER = [ren[k] for k in arms]
        cap = df.drop_duplicates("oid")
        refs = {"gt": {c: float(cap[f"gt_{c}"].mean()) for c in ("fill", "logn", "area")}}
        res = {}
        for y in ("s0", "s6"):
            for m in ("F", "S"):
                res[(y, m)] = FC.analyse(df, y, m, refs, B)["rows"]
        md += [f"\n## {ds} (n={cap.shape[0]} captions, GT fill {refs['gt']['fill']:.3f}; Δ vs {lbl[ref]})\n",
               "| model | loss | fill | dense | raw S@1 tol0 | fill-ctl tol0 [95% CI] | size+fill-ctl tol0 | Δ size+fill vs ref (p) | raw S@1 1e-6 | size+fill-ctl 1e-6 | Δ (p) |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in arms:
            a = ren[k]; x = df[df.arm == a]
            F0 = res[("s0", "F")][f"gt|{a}"]; S0 = res[("s0", "S")][f"gt|{a}"]; S6 = res[("s6", "S")][f"gt|{a}"]
            dp = lambda r: "ref" if k == ref else f"{100 * r['diff']:+.1f}pp ({'<.001' if r['p'] < .001 else f'{r[chr(112)]:.3f}'})"
            md.append(f"| {lbl[k]} | {loss[k]} | {x.fill.mean():.3f} | {x.dense.mean():.3f} | {x.s0.mean():.3f} | {F0['est']:.3f} [{F0['lo']:.3f}, {F0['hi']:.3f}] | "
                      f"{S0['est']:.3f} [{S0['lo']:.3f}, {S0['hi']:.3f}] | {dp(S0)} | {x.s6.mean():.3f} | {S6['est']:.3f} | {dp(S6)} |")
        print("\n".join(md[-len(arms) - 3:]), flush=True)
    open(f"{P}/T2_fill_controlled.md", "w").write("\n".join(md) + "\n")
