"""Gate 1 (notes/dpo_validation_plan.md): pair quality + credit assignment (R1), from build_pairs triples.
(AI-generated, 2026-11-28, for rapid experiments; see AI_USE_LOG.md)

For each triple (P, y_w, y_l) and each m:
  local-signal(m)  = P ⊕ y_l[:m'] is UNSTABLE   (the rejected window itself already contains the failure)
  chosen-ok(m)     = P ⊕ y_w[:m'] is STABLE
  m' = min(m, |y_w|, |y_l|)  (same truncation as to_local; uses the common-prefix-stripped P like build_pairs)
Pass (plan): local-signal rate at m=5 >= 50%; < 30% => DPO-local m=5 is mostly label noise.
physics_signal_rate = unstable WITHOUT floating bricks (EC2 gate 2026-11-28: all m<=5 signals were floating).
Also: shortest k such that P ⊕ y_l[:k] is unstable ("culprit depth"), searched over k<=max_k.
Runs on CPU; needs the WLS gurobi.lic (or --no_gurobi for connectivity-only smoke tests). Cached by build txt.

Usage: python -m brickrl.pair_quality --triples data/pairs_pilot/triples.jsonl --m 1 5 20 --out data/pairs_pilot/gate1.json
"""
import argparse
import json

import numpy as np
from brickgpt.data import BrickStructure

from .build_pairs import common_prefix_len, join
from .io_utils import read_jsonl
from .stability_tol import raw_solve, scores_at_tol


class Checker:
    def __init__(self, gurobi: bool, tols=(0.0,)):
        self.gurobi, self.cache, self.tols = gurobi, {}, tuple(tols)

    def check_tols(self, ls: list[str]) -> dict:
        """{tol: stable} from ONE solve (brickrl.stability_tol); floating => unstable at every tol."""
        key = ("tols", join(ls))
        if key not in self.cache:
            b = BrickStructure.from_txt(join(ls))
            if b.has_floating_bricks() or not self.gurobi:
                st = self.check(ls)[0]
                self.cache[key] = {t: st for t in self.tols}
            else:
                raw = raw_solve(b)
                self.cache[key] = {t: bool(scores_at_tol(b, raw, t).max() < 1) for t in self.tols}
        return self.cache[key]

    def check(self, ls: list[str]) -> tuple[bool, bool]:
        """(stable, has_floating). Floating = trivially unstable, no physics solve needed."""
        key = join(ls)
        if key not in self.cache:
            b = BrickStructure.from_txt(key)
            self.cache[key] = (bool(b.is_stable() if self.gurobi else b.is_connected()), bool(b.has_floating_bricks()))
        return self.cache[key]

    def stable(self, ls: list[str]) -> bool:
        return self.check(ls)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", required=True)
    ap.add_argument("--m", type=int, nargs="+", default=[1, 5, 20])
    ap.add_argument("--max_k", type=int, default=40, help="culprit-depth search limit")
    ap.add_argument("--no_strip_common", action="store_true")
    ap.add_argument("--no_gurobi", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tols", type=float, nargs="*", default=[],
                    help="also report local-signal rate at these residual tolerances, e.g. 1e-6 (one solve each)")
    args = ap.parse_args()

    chk = Checker(not args.no_gurobi, [0.0] + args.tols)
    tol_sig = {m: {t: [] for t in args.tols} for m in args.m}
    res = {m: {"signal": [], "physics": [], "chosen_ok": []} for m in args.m}
    n_empty = 0
    depth, n = [], 0
    for t in read_jsonl(args.triples):
        P, y_w, y_l = t["P"], t["y_w"], t["y_l"]
        if not args.no_strip_common:
            c = min(common_prefix_len(y_w, y_l), len(y_w) - 1, len(y_l) - 1)
            P, y_w, y_l = P + y_w[:c], y_w[c:], y_l[c:]
        n += 1
        n_empty += not t["P"]
        for m in args.m:
            k = min(m, len(y_w), len(y_l))
            st, fl = chk.check(P + y_l[:k])
            res[m]["signal"].append(not st)
            res[m]["physics"].append((not st) and not fl)   # unstable WITHOUT floating bricks = real physics signal
            if args.tols:
                ct = chk.check_tols(P + y_l[:k])
                for t in args.tols:
                    tol_sig[m][t].append(not ct[t])
            res[m]["chosen_ok"].append(chk.stable(P + y_w[:k]))
        d = next((k for k in range(1, min(len(y_l), args.max_k) + 1) if not chk.stable(P + y_l[:k])), None)
        depth.append(d)
    found = [d for d in depth if d is not None]
    out = dict(
        n_pairs=n, n_empty_prefix=n_empty, n_solves=len(chk.cache), gurobi=chk.gurobi,
        per_m={m: dict(local_signal_rate=float(np.mean(r["signal"])) if n else None,
                       physics_signal_rate=float(np.mean(r["physics"])) if n else None,
                       chosen_stable_rate=float(np.mean(r["chosen_ok"])) if n else None) for m, r in res.items()},
        local_signal_rate_at_tol={m: {str(t): float(np.mean(v)) for t, v in d.items() if v} for m, d in tol_sig.items()},
        culprit_depth=dict(found=len(found), not_found_within_max_k=n - len(found),
                           median=float(np.median(found)) if found else None,
                           p90=float(np.percentile(found, 90)) if found else None,
                           hist={str(k): found.count(k) for k in sorted(set(found))}),
    )
    s = json.dumps(out, indent=1)
    print(s)
    if args.out:
        open(args.out, "w").write(s)


if __name__ == "__main__":
    main()
