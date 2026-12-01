"""dev131 drift metrics per run (AI-generated, Claude cloud Controller, 2026-12-01; Fable 2 request).
Geometry features as bon/bon_pairs.py feats(): n, height, fill (voxels / bbox volume), holes, dlayer, small, one.
Per category (chairs 03001627, tables 04379243) and overall: n_ratio (n/GT n), truncation (n >= cap, cap = run's max bricks or
--cap), fill, fill>GT+0.1 rate (geometric proxy; the VLM solid-box label comes from the DSG thread), height and
height - GT height (median, P10-P90 share vs GT prior), stable@tol from failures.json when present.
usage: dev131_drift.py <run_dir> <eval.json> <out.json> [--cap N] [--ref <ep2_run_dir>]"""
import json, re, sys, ast, statistics as S
import numpy as np
PAT = re.compile(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)")
parse = lambda t: [tuple(map(int, m.groups())) for m in PAT.finditer(t or "")]
def feats(bs):
    if not bs: return None
    Z = max(b[4] for b in bs) + 1; g = np.zeros((20, 20, Z), bool)
    for h, w, x, y, z in bs: g[x:x + h, y:y + w, z] = True
    xs, ys, zs = np.where(g); vol = (np.ptp(xs) + 1) * (np.ptp(ys) + 1) * (np.ptp(zs) + 1)
    area = g.sum((0, 1)); top = g[:, :, int(np.argmax(area))]; tx, ty = np.where(top)
    dl = [(g[:, :, z] ^ g[:, :, z + 1]).sum() / max(1, (g[:, :, z] | g[:, :, z + 1]).sum()) for z in range(Z - 1)]
    return dict(n=len(bs), height=Z, fill=float(g.sum() / vol), holes=float(1 - top.sum() / ((np.ptp(tx) + 1) * (np.ptp(ty) + 1))),
                dlayer=float(np.mean(dl)) if dl else 0.0, small=sum(h * w <= 2 for h, w, *_ in bs) / len(bs))
def gt_txt(e):
    m = e["messages"]; m = ast.literal_eval(m) if isinstance(m, str) else m
    return next((x["content"] for x in reversed(m) if x["role"] == "assistant"), "")
def run_rows(run, ev):
    gen = {x["object_id"]: x for x in json.load(open(f"{run}/generated_dataset.json"))}
    out = []
    for e in ev:
        g = gen.get(e["object_id"]);
        if g is None: continue
        txt = g.get("output") or gt_txt(g)
        out.append(dict(object_id=e["object_id"], cat=e["category_id"], f=feats(parse(txt)), gt=feats(parse(gt_txt(e)))))
    return out
def main():
    a = sys.argv[1:]; run, evp, outp = a[:3]; cap = int(a[a.index("--cap") + 1]) if "--cap" in a else None
    ev = json.load(open(evp)); rows = run_rows(run, ev)
    try:
        fb = {b["object_id"]: b for b in json.load(open(f"{run}/failures.json"))["builds"]}
    except Exception: fb = {}
    res = {}
    for name, sel in (("all", lambda r: True), ("chairs", lambda r: r["cat"] == "03001627"), ("tables", lambda r: r["cat"] == "04379243")):
        R = [r for r in rows if sel(r) and r["f"] and r["gt"]]
        if not R: continue
        gh = sorted(r["gt"]["height"] for r in R); p10, p90 = gh[len(gh) // 10], gh[(9 * len(gh)) // 10]
        res[name] = dict(n=len(R), n_ratio_mean=S.mean(r["f"]["n"] / r["gt"]["n"] for r in R),
                         n_ratio_median=S.median(r["f"]["n"] / r["gt"]["n"] for r in R),
                         truncation=(sum(r["f"]["n"] >= cap for r in R) / len(R)) if cap else None, cap=cap,
                         fill=S.mean(r["f"]["fill"] for r in R), fill_gt=S.mean(r["gt"]["fill"] for r in R),
                         fill_gt_plus_0p1=sum(r["f"]["fill"] > r["gt"]["fill"] + 0.1 for r in R) / len(R),
                         height_median=S.median(r["f"]["height"] for r in R), gt_height_median=S.median(gh),
                         dheight_median=S.median(r["f"]["height"] - r["gt"]["height"] for r in R),
                         height_outside_gt_p10_p90=sum(not (p10 <= r["f"]["height"] <= p90) for r in R) / len(R),
                         height_hist={str(k): v for k, v in sorted(__import__("collections").Counter(r["f"]["height"] for r in R).items())},
                         dlayer=S.mean(r["f"]["dlayer"] for r in R), small=S.mean(r["f"]["small"] for r in R))
        for t in ("0", "1e-06", "1e-6"):
            k = [b for b in (fb.get(r["object_id"]) for r in R) if b]
            v = [b.get(f"stable@{t}", b.get("stable", {}).get(t) if isinstance(b.get("stable"), dict) else None) for b in k]
            v = [x for x in v if x is not None]
            if v: res[name][f"stable@{t}"] = sum(map(bool, v)) / len(v)
    json.dump(dict(run=run, summary=res, rows=rows), open(outp, "w"), indent=1)
    print(json.dumps(res, indent=1))
if __name__ == "__main__": main()
