"""FVB prefix scan (AI-generated, Claude cloud Controller, 2026-12-01).
Cut = LONGEST prefix that is fully grounded (no floating brick), collision-free and Gurobi tol0 stable
(same solver call as fvb_check.py). Search: layer boundaries top-down, then brick-by-brick refine above the
last passing layer. Skip build if full build passes or no prefix >=1 brick passes.
usage: fvb_scan.py <bNN> <out_prefix> <builds.jsonl> [more.jsonl ...]
Writes <out_prefix>_{chairs,tables}.jsonl (sampler format), <out_prefix>_log.jsonl (every test), <out_prefix>_summary.json"""
import json, os, sys, time, re
from multiprocessing import Pool
CAT = {"03001627": "chairs", "04379243": "tables"}

def test(lines, n):
    from brickgpt.data import BrickStructure
    from brickrl.rollback_logger import per_brick_stress
    from brickrl.stability_tol import raw_solve, scores_at_tol
    t = time.time(); b = BrickStructure.from_txt("".join(l + "\n" for l in lines[:n]))
    fl = [i for i, x in enumerate(b.bricks) if b.brick_floats(x)]
    if fl: return dict(n=n, ok=False, why="float", n_float=len(fl), s=round(time.time() - t, 3))
    if b.has_collisions(): return dict(n=n, ok=False, why="coll", s=round(time.time() - t, 3))
    st = per_brick_stress(b, scores_at_tol(b, raw_solve(b), 0.0)); m = max(st)
    return dict(n=n, ok=bool(m < 1), why=None if m < 1 else "unstable", max_stress=float(m),
                ff=next((i for i, s in enumerate(st) if s >= 1), None), s=round(time.time() - t, 3))

def scan(row):
    lines = [l for l in row["build_txt"].split("\n") if l.strip()]
    z = [int(re.search(r"\((-?\d+),(-?\d+),(-?\d+)\)", l).group(3)) for l in lines]
    N = len(lines); t0 = time.time(); log = []
    def T(n):
        r = test(lines, n) if min(z[:n]) == 0 else dict(n=n, ok=False, why="not_ground_z0", s=0.0); log.append(r); return r["ok"]
    if T(N): return dict(row=row, cut=None, reason="full_passes", log=log, N=N, sec=time.time() - t0)
    bounds = sorted({n for n in range(1, N) if z[n - 1] < z[n]}, reverse=True)  # prefix lengths ending a layer
    base = None
    for n in bounds:
        if T(n): base = n; break
    nxt = min([n for n in bounds if base is not None and n > base] + [N])
    lo = base if base is not None else 0
    best = base
    for n in range(nxt - 1, lo, -1):  # refine bricks above last passing layer, longest first
        if n in bounds: continue
        if T(n): best = n; break
    if best is None or best < 1: return dict(row=row, cut=None, reason="none_pass", log=log, N=N, sec=time.time() - t0)
    return dict(row=row, cut=best, reason="ok", log=log, N=N, sec=time.time() - t0)

def main():
    bnn, outp, ins = sys.argv[1], sys.argv[2], sys.argv[3:]
    gt = {}
    try:
        for l in open("data/pool_new_captions.jsonl"):
            d = json.loads(l); gt[d["prefix_id"]] = d
    except FileNotFoundError: pass
    rows = [json.loads(l) for f in ins for l in open(f) if l.strip()]
    seen = set(); rows = [r for r in rows if not (r["sample_id"] in seen or seen.add(r["sample_id"]))]
    with Pool(int(os.environ.get("NPROC", "3"))) as p: res = p.map(scan, rows, chunksize=1)
    outs = {c: open(f"{outp}_{c}.jsonl", "w") for c in CAT.values()}
    lg = open(f"{outp}_log.jsonl", "w"); summ = dict(batch=bnn, builds_in=len(rows), cuts=0, skipped={}, per_cat={}, solve_s=0.0)
    for r in res:
        row = r["row"]; summ["solve_s"] += r["sec"]
        lg.write(json.dumps(dict(sample_id=row["sample_id"], N=r["N"], cut=r["cut"], reason=r["reason"], sec=round(r["sec"], 2), tests=r["log"])) + "\n")
        if r["cut"] is None: summ["skipped"][r["reason"]] = summ["skipped"].get(r["reason"], 0) + 1; continue
        n, N = r["cut"], r["N"]; spid = row.get("source_prefix_id", row["prefix_id"]); g = gt.get(spid, {})
        lines = [l for l in row["build_txt"].split("\n") if l.strip()]
        j = row.get("j", row["sample_id"].rsplit("_", 1)[-1])
        o = dict(src="fvb_scan", cut_method="scan", source_prefix_id=spid, j=j, caption=row["caption"], category=row["category"],
                 uid=row["uid"], prefix_txt="".join(l + "\n" for l in lines[:n]), prefix_len=n, cut_idx=n,
                 gt_n=row.get("gt_n", g.get("gt_n")), gt_height=row.get("gt_height", g.get("gt_height")),
                 gt_bricks=g.get("gt_bricks"), source_sample=row["sample_id"], n_source_bricks=N,
                 cut_frac=round(n / N, 4), near_scratch=bool(n < 5 or n / N < 0.10), near_end=bool(n / N > 0.90),
                 scan_source=row.get("scan_source", "candidates"), batch=bnn,
                 prefix_id=f"{spid}__{j}scan", order=0)
        c = CAT.get(row["category"], "other"); outs.setdefault(c, open(f"{outp}_{c}.jsonl", "w")).write(json.dumps(o) + "\n")
        summ["cuts"] += 1; summ["per_cat"].setdefault(c, []).append(o["cut_frac"])
    [f.close() for f in outs.values()]; lg.close()
    import statistics as S
    for c, v in summ["per_cat"].items():
        v = sorted(v); q = S.quantiles(v, n=4) if len(v) > 1 else [v[0]] * 3
        summ["per_cat"][c] = dict(n=len(v), q1=round(q[0], 3), median=round(q[1], 3), q3=round(q[2], 3),
                                  near_scratch=None, fracs=v)
    for c in summ["per_cat"]:
        rs = [json.loads(l) for l in open(f"{outp}_{c}.jsonl")]
        summ["per_cat"][c]["near_scratch"] = sum(x["near_scratch"] for x in rs); summ["per_cat"][c]["near_end"] = sum(x["near_end"] for x in rs)
    summ["solve_s"] = round(summ["solve_s"], 1); summ["tests"] = sum(len(r["log"]) for r in res)
    json.dump(summ, open(f"{outp}_summary.json", "w"), indent=1); print(json.dumps(summ))
if __name__ == "__main__": main()
