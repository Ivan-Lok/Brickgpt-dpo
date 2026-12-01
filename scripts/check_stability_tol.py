"""Check brickrl.stability_tol against upstream (needs Gurobi WLS for real-size builds).
(AI-generated, 2026-11-28; see AI_USE_LOG.md)
 1. tol=0 scores == upstream BrickStructure.stability_scores() exactly (same voxel grid)
 2. how many bricks / structures change verdict at --tol (default 1e-6)
Usage: uv run python scripts/check_stability_tol.py --n 10 [--txt_dir runs/gates/p_empty_examples]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from brickgpt.data import BrickStructure  # noqa: E402

from brickrl.stability_tol import per_brick_raw, raw_solve, scores_at_tol  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="eval_dataset GT builds, cut at 1/3 and 2/3 and full")
    ap.add_argument("--txt_dir", default=None, help="also check every *.txt brick file in this dir")
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()
    builds = []
    for r in json.load(open(ROOT / "data" / "eval_dataset.json"))[: args.n]:
        ls = [ln for ln in r["messages"][-1]["content"].split("\n") if ln.strip()]
        builds += ["\n".join(ls[: k]) for k in (len(ls) // 3, 2 * len(ls) // 3, len(ls)) if k]
    if args.txt_dir:
        builds += [p.read_text() for p in sorted(Path(args.txt_dir).glob("*.txt"))]
    n_same = n_flip = 0
    for t in builds:
        b = BrickStructure.from_txt(t)
        up = b.stability_scores()
        raw = raw_solve(b)
        s0, st = scores_at_tol(b, raw, 0.0), scores_at_tol(b, raw, args.tol)
        same = np.array_equal(up, s0)
        n_same += same
        f0 = [i for i, x in enumerate(b.bricks) if np.any(s0[x.slice] >= 1)]
        ft = [i for i, x in enumerate(b.bricks) if np.any(st[x.slice] >= 1)]
        n_flip += (len(f0) > 0) != (len(ft) > 0)
        res, _ = per_brick_raw(b, raw)
        nz = [r for r in (res or []) if r]
        print(f"{len(b):4d} bricks  tol0==upstream {same}  flagged tol0 {len(f0):3d} (first {f0[:1]})  "
              f"tol {args.tol:g} {len(ft):3d} (first {ft[:1]})  max residual {max(nz) if nz else 0:.2e}")
    print(f"\ntol=0 identical to upstream: {n_same}/{len(builds)}; structure verdict changed at tol: {n_flip}")
    assert n_same == len(builds), "tol=0 does NOT reproduce upstream"


if __name__ == "__main__":
    main()
