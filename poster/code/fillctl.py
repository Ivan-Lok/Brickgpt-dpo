"""Fill-controlled Stable@1 (LC-AlpacaEval-style). AI-generated (Claude, 2026-12-02), CPU only, no GPU / box jobs.
Per dataset (dev131, dev2), all arms stacked, one row per (arm, caption):
  F  (main, requested): logit P(stable) = a_arm + b*fill + caption FE
  S  (size, LC length analogue): + log(n_bricks) + mean brick area
  Fnofe (literal brief): a_arm + b*fill + table   (no caption FE; between-caption confounded, sensitivity only)
Controlled Stable@1(arm) = mean over captions of P(stable | arm, covariates = reference, caption FE).
Reference: GT mean (fill .320 dev131 / .339 dev2; GT mean log n and area) and pooled mean over all arms.
CI and p vs ep2: caption-cluster bootstrap (resample captions with replacement, refit), percentile.
fill = voxels / bbox volume, same feats() as harvest2/dev131_drift.py. Stability labels = failures.json (Gurobi, tol 0 and 1e-6)."""
import json, re, sys, os, glob, ast
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings("ignore")
PAT = re.compile(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)")
def feats(txt):
    bs = [tuple(map(int, m.groups())) for m in PAT.finditer(txt or "")]
    if not bs: return dict(fill=np.nan, logn=np.nan, area=np.nan)
    Z = max(b[4] for b in bs) + 1; g = np.zeros((20, 20, Z), bool)
    for h, w, x, y, z in bs: g[x:x + h, y:y + w, z] = True
    xs, ys, zs = np.where(g); vol = (np.ptp(xs) + 1) * (np.ptp(ys) + 1) * (np.ptp(zs) + 1)
    return dict(fill=float(g.sum() / vol), logn=float(np.log(len(bs))), area=float(np.mean([h * w for h, w, *_ in bs])))
def gt_txt(e):
    m = e["messages"]; m = ast.literal_eval(m) if isinstance(m, str) else m
    return next((x["content"] for x in reversed(m) if x["role"] == "assistant"), "")

LOSS = {"sft": "SFT", "ep2": "DPO", "ep3": "DPO", "ep4": "DPO", "ld_prefix_36": "LD-DPO (α .5)", "ld_prefix_72": "LD-DPO (α .5)",
        "fvb_fill_s24": "DPO+NLL (rpo 1.0)", "fvb_it1_e2": "DPO+NLL (rpo 1.0)", "stab_h2_it1_e2": "DPO+NLL (rpo 1.0)",
        "rft_nd_v3_hi": "SFT on self (RFT)", "rft_big_100": "SFT self+GT", "rft_big_50": "SFT self+GT",
        "rft_seq_250": "SFT GT", "rft_seq_full": "SFT GT"}
NAME = {"sft": "SFT", "ep2": "ep2", "ep3": "ep3", "ep4": "ep4", "ld_prefix_36": "LD-DPO 36", "ld_prefix_72": "LD-DPO 72",
        "fvb_fill_s24": "fill-balanced", "fvb_it1_e2": "FVB", "stab_h2_it1_e2": "stab-h2", "rft_nd_v3_hi": "v3-hi",
        "rft_big_50": "GT-M 50%", "rft_big_100": "GT-M 100%", "rft_seq_250": "GT-S 250", "rft_seq_full": "GT-S full"}
SAMPLER_FAST = {"ld_prefix_36", "ld_prefix_72"}  # fast_fp32 sampler (report-only per rule)
ORDER = list(NAME)
COV = {"F": ["fill"], "S": ["fill", "logn", "area"], "Fnofe": ["fill"]}

def load(root, ds):
    ev = json.load(open(f"{root}/eval_{ds}.json"))
    gt = pd.DataFrame([dict(oid=e["object_id"], table=int(e["category_id"] == "04379243"), **{f"gt_{k}": v for k, v in feats(gt_txt(e)).items()}) for e in ev])
    rows = []
    for d in sorted(glob.glob(f"{root}/{ds}__*")):
        arm = d.split("__", 1)[1]
        fb = {b["object_id"]: b for b in json.load(open(f"{d}/failures.json"))["builds"]}
        for l in open(f"{d}/per_sample.jsonl"):
            r = json.loads(l); b = fb[r["object_id"]]
            rows.append(dict(arm=arm, oid=r["object_id"], s0=int(bool(b["stable@0"])), s6=int(bool(b["stable@1e-06"])), **feats(r.get("output"))))
    df = pd.DataFrame(rows).merge(gt, on="oid")
    df["dense"] = (df.fill > df.gt_fill + .1).astype(int)
    return df

def irls(X, y, w=None, it=60):
    b = np.zeros(X.shape[1]); w = np.ones(len(y)) if w is None else w
    for _ in range(it):
        eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta)); W = w * np.maximum(p * (1 - p), 1e-10)
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1]); g = X.T @ (w * (y - p))
        step = np.linalg.solve(H, g); b += step
        if np.max(np.abs(step)) < 1e-8: break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se

def fit(df, y, arms, model, oids, w=None):
    """columns: arms | covariates | (table) or caption FE (first caption = baseline). df rows must cover oids."""
    A = (np.asarray(df.arm.values, dtype=object)[:, None] == np.array(arms, dtype=object)[None]).astype(float)
    C = df[COV[model]].values
    if model == "Fnofe": E = df[["table"]].values.astype(float)
    else:
        idx = {o: i for i, o in enumerate(oids)}; ci = df.oid.map(idx).values
        E = np.zeros((len(df), len(oids) - 1)); m = ci > 0; E[np.where(m)[0], ci[m] - 1] = 1
    X = np.hstack([A, C, E]); b, se = irls(X, df[y].values.astype(float), w)
    return dict(a=b[:len(arms)], c=b[len(arms):len(arms) + C.shape[1]], se_c=se[len(arms):len(arms) + C.shape[1]],
                e=b[len(arms) + C.shape[1]:], model=model, oids=oids)

def controlled(r, arms, caps, ref):
    """mean over caption rows (caps: oid, table; may contain duplicates) of P(stable | arm, covariates = ref)"""
    cv = float(np.dot(r["c"], [ref[c] for c in COV[r["model"]]]))
    if r["model"] == "Fnofe": e = r["e"][0] * caps.table.values
    else:
        idx = {o: i for i, o in enumerate(r["oids"])}; ci = caps.oid.map(idx).values
        e = np.where(ci > 0, r["e"][np.maximum(ci - 1, 0)], 0.0)
    return {a: float(np.mean(1 / (1 + np.exp(-(r["a"][i] + cv + e))))) for i, a in enumerate(arms)}

def analyse(df, y, model, refs, B, seed=0):
    arms = [a for a in ORDER if a in set(df.arm)]
    df = df.dropna(subset=COV[model]).reset_index(drop=True)
    caps = df.drop_duplicates("oid")[["oid", "table"]].reset_index(drop=True); oids = list(caps.oid)
    res = fit(df, y, arms, model, oids)
    point = {k: controlled(res, arms, caps, r) for k, r in refs.items()}
    rng = np.random.default_rng(seed); boots = {k: [] for k in refs}
    for _ in range(B):
        cnt = pd.Series(rng.choice(oids, len(oids))).value_counts()  # cluster bootstrap = caption weights
        w = df.oid.map(cnt).fillna(0).values; keep = w > 0
        sub = df[keep].reset_index(drop=True); boids = [o for o in oids if o in cnt.index]
        r = fit(sub, y, arms, model, boids, w[keep])
        bc = caps[caps.oid.isin(cnt.index)].copy(); bc = bc.loc[bc.index.repeat(bc.oid.map(cnt).values)]
        for k, ref in refs.items(): boots[k].append(controlled(r, arms, bc, ref))
    out = {}
    for k in refs:
        bt = pd.DataFrame(boots[k])
        for a in arms:
            d = bt[a] - bt["ep2"]
            out[f"{k}|{a}"] = dict(est=point[k][a], lo=bt[a].quantile(.025), hi=bt[a].quantile(.975),
                                   diff=point[k][a] - point[k]["ep2"], dlo=d.quantile(.025), dhi=d.quantile(.975),
                                   p=(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if a != "ep2" else None))
    coefs = {c: (float(res["c"][i]), float(res["se_c"][i])) for i, c in enumerate(COV[model])}
    return dict(rows=out, coefs=coefs, nboot=B)

if __name__ == "__main__":
    root, outdir = sys.argv[1], sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    os.makedirs(outdir, exist_ok=True); allres = {}
    for ds in ("dev131", "dev2"):
        df = load(root, ds); df.to_csv(f"{outdir}/rows_{ds}.csv", index=False)
        cap = df.drop_duplicates("oid")
        refs = {"gt": {c: float(cap[f"gt_{c}"].mean()) for c in ("fill", "logn", "area")},
                "pooled": {c: float(df[c].mean()) for c in ("fill", "logn", "area")}}
        raw = df.groupby("arm").agg(n=("s0", "size"), s0=("s0", "mean"), s6=("s6", "mean"), fill=("fill", "mean"), dense=("dense", "mean"),
                                    n_bricks=("logn", lambda s: float(np.exp(s).mean())), area=("area", "mean"),
                                    snd0=("s0", lambda s: 0)).to_dict("index")
        for a in raw: x = df[df.arm == a]; raw[a]["snd0"] = float(((x.s0 == 1) & (x.dense == 0)).mean())
        allres[ds] = dict(refs=refs, raw=raw, fits={})
        for y in ("s0", "s6"):
            for model in ("F", "S", "Fnofe"):
                if y == "s6" and model == "Fnofe": continue
                allres[ds]["fits"][f"{y}_{model}"] = r = analyse(df, y, model, refs, B)
                print(ds, y, model, r["coefs"], flush=True)
    json.dump(allres, open(f"{outdir}/fillctl_results.json", "w"), indent=1, default=float)
