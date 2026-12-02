"""Failure decomposition for eval runs: stable / floating / physics per build (RB-off evals).
(AI-generated, 2026-11-28; see AI_USE_LOG.md)

  floating : the build has an ungrounded component (incl. a brick with nothing above/below, which is
             BrickGPT's has_floating_bricks). Pure python, no Gurobi (brickrl.connectivity_guard).
  physics  : fully connected but Gurobi says unstable.
  stable   : connected and Gurobi stable.
Gurobi is run only on connected builds, once, and judged at every --tols value (0 = strict upstream,
what Stable@1 uses; 1e-6 = noise-tolerant, see stability_tol.py). Without --gurobi you get only
floating vs connected.

Also: floating_bricks (bricks in ungrounded components), n_bricks, GT size stratum (--cutoff on the GT
brick count from the eval prompt's assistant message), and optional paired comparison vs a baseline run
(exact McNemar on "any floating" and on stable, same prompts).

Usage:
  python -m brickrl.classify_failures --run runs/brickgpt/tc131_s42 --gurobi --tols 0 1e-6 \
      --cutoff 120 --out runs/brickgpt/tc131_s42/failures.json [--baseline runs/sft/failures.json]
--run accepts a run dir (generations/*.json or generated_dataset.json) or a json file of rows.
"""
import argparse
import json
from math import comb
from pathlib import Path

from .connectivity_guard import components, parse


def load_rows(run: str) -> list[dict]:
    p = Path(run)
    if p.is_file():
        return json.load(open(p))
    if (p / "generated_dataset.json").exists():
        return json.load(open(p / "generated_dataset.json"))
    return [json.load(open(f)) for f in sorted((p / "generations").glob("*.json"))]


def gt_size(row) -> int | None:
    for m in row.get("messages", []):
        if m.get("role") == "assistant":
            return len(parse(m["content"]))
    return None


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def classify(rows, gurobi: bool, tols) -> list[dict]:
    if gurobi:
        from brickgpt.data import BrickStructure
        from .stability_tol import raw_solve, scores_at_tol
    out = []
    for r in rows:
        txt = r.get("output", "")
        b = parse(txt)
        comps = components(b) if b else []
        fl = [c for c in comps if not c["grounded"]]
        rec = dict(object_id=r.get("object_id"), category_id=r.get("category_id"), n_bricks=len(b),
                   gt_bricks=gt_size(r), floating=bool(fl), empty=not b,
                   floating_bricks=sum(len(c["idx"]) for c in fl), n_regenerations=r.get("n_regenerations"))
        if gurobi:
            for t in tols:
                rec[f"stable@{t:g}"] = False
            if b and not fl:
                bs = BrickStructure.from_txt(txt)
                if bs.has_collisions():
                    rec["collision"] = True
                else:
                    raw = raw_solve(bs)
                    for t in tols:
                        rec[f"stable@{t:g}"] = bool(scores_at_tol(bs, raw, t).max() < 1)
            for t in tols:
                rec[f"type@{t:g}"] = "empty" if not b else "floating" if rec["floating"] else (
                    "stable" if rec[f"stable@{t:g}"] else "physics")
        out.append(rec)
    return out


def summarize(recs, tols, gurobi, cutoff=None) -> dict:
    def block(rs):
        n = len(rs)
        s = dict(n=n, floating_rate=sum(r["floating"] for r in rs) / max(1, n),
                 floating_bricks_mean=sum(r["floating_bricks"] for r in rs) / max(1, n),
                 n_bricks_mean=sum(r["n_bricks"] for r in rs) / max(1, n))
        if gurobi:
            for t in tols:
                for k in ("stable", "floating", "physics", "empty"):
                    s[f"{k}@{t:g}"] = sum(r[f"type@{t:g}"] == k for r in rs) / max(1, n)
        return s
    res = dict(all=block(recs))
    if cutoff is not None:
        res[f"small_gt<={cutoff}"] = block([r for r in recs if (r["gt_bricks"] or 0) <= cutoff])
        res[f"big_gt>{cutoff}"] = block([r for r in recs if (r["gt_bricks"] or 0) > cutoff])
    return res


def paired(recs, base, tols, gurobi) -> dict:
    a = {r["object_id"]: r for r in recs}
    b = {r["object_id"]: r for r in base}
    ids = sorted(set(a) & set(b))
    keys = [("floating", True)] + ([(f"stable@{t:g}", False) for t in tols] if gurobi else [])
    out = dict(n_paired=len(ids))
    for k, bad in keys:
        # discordant: model fixed it vs model broke it
        fixed = sum(bool(b[i][k]) == bad and bool(a[i][k]) != bad for i in ids)
        broke = sum(bool(b[i][k]) != bad and bool(a[i][k]) == bad for i in ids)
        out[k] = dict(improved=fixed, worsened=broke, mcnemar_p=mcnemar_exact(fixed, broke))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gurobi", action="store_true")
    ap.add_argument("--tols", type=float, nargs="+", default=[0.0, 1e-6])
    ap.add_argument("--cutoff", type=int, default=None, help="GT brick count: small <= cutoff < big")
    ap.add_argument("--baseline", default=None, help="another failures.json (per-build recs) for paired tests")
    args = ap.parse_args()

    recs = classify(load_rows(args.run), args.gurobi, args.tols)
    res = dict(summary=summarize(recs, args.tols, args.gurobi, args.cutoff), args=vars(args))
    if args.baseline:
        res["paired_vs_baseline"] = paired(recs, json.load(open(args.baseline))["builds"], args.tols, args.gurobi)
    res["builds"] = recs
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "builds"}, indent=1))


if __name__ == "__main__":
    main()
