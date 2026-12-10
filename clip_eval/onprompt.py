#!/usr/bin/env python3
"""'Stable AND on-prompt' per model from clip_eval/metrics.py's per_caption.csv. (AI-generated, planner thread, 2026-11-30)

on-prompt = CLIPScore(caption, render) >= the q-th percentile of GT's own CLIPScores (q=10 primary; 5 and 25 shown as
a sensitivity check). A caption whose build has no score (empty / excluded / not rendered) counts as NOT on-prompt, and
the count is reported. "stable" is the per_caption.csv column (stable@0 from the run's failures.json).
Rates: Wilson 95% CI (same as gp_summary.md). Paired: exact two-sided sign test on discordant captions (+/−, p).
Pure Python. Prints markdown; with --out it also writes that file, and refuses to overwrite an existing one.

    python3 clip_eval/onprompt.py runs/clip_eval/results/<folder>/per_caption.csv [--ref prefix --ref sft] [--out x.md]
"""
import argparse
import csv
import math
import sys
from pathlib import Path


def pct(xs, q):
    """numpy's default ('linear') percentile."""
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100
    f = math.floor(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def sign_p(plus, minus):
    n = plus + minus
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(plus, minus) + 1)) / 2 ** n)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def rate(flags):
    k, n = sum(flags), len(flags)
    lo, hi = wilson(k, n)
    return f"{k / n:.3f} [{lo:.3f}, {hi:.3f}]" if n else "–"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+", help="one or more per_caption.csv (merged; GT rows needed in one of them)")
    ap.add_argument("--ref", action="append", help="paired reference model(s); default: prefix and sft if present")
    ap.add_argument("--q", type=float, default=10.0, help="GT percentile for the on-prompt threshold")
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    by = {}
    for path in a.csv:
        for r in csv.DictReader(open(path)):
            by.setdefault(r["model"], {})[r["object_id"]] = r
    if "gt" not in by:
        sys.exit("no gt rows in " + " ".join(a.csv))
    ids = sorted(by["gt"])
    gclip = [num(r["clip"]) for r in by["gt"].values() if num(r["clip"]) is not None]
    qs = sorted({5.0, a.q, 25.0})
    tau = {q: pct(gclip, q) for q in qs}
    models = [m for m in by if m != "gt"]
    refs = [m for m in (a.ref or ["prefix", "sft"]) if m in by]

    def per(m, t):
        """{oid: (stable, on_prompt, missing_score)} over GT's caption set."""
        out = {}
        for o in ids:
            r = by[m].get(o)
            st = r is not None and num(r.get("stable")) == 1
            c = None if r is None else num(r.get("clip"))
            out[o] = (st, c is not None and c >= t, c is None)
        return out

    lines = [f"# Stable AND on-prompt ({', '.join(Path(p).parent.name for p in a.csv)})", "",
             f"on-prompt = CLIP >= GT p{a.q:g} = {tau[a.q]:.4f} (GT p5 {tau[5.0]:.4f}, p25 {tau[25.0]:.4f}; "
             f"n_GT = {len(gclip)}). No score = not on-prompt.", "",
             f"| model | n | no score | Stable@1 tol 0 | on-prompt | **stable AND on-prompt** | on-prompt among stable "
             f"| S∧O @p5 | S∧O @p25 | mean CLIP | mean DINO vs GT |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    cache = {}
    for m in models:
        f = {q: per(m, tau[q]) for q in qs}
        cache[m] = f[a.q]
        fl = list(f[a.q].values())
        st = [s for s, _, _ in fl]
        on = [o for _, o, _ in fl]
        so = [s and o for s, o, _ in fl]
        on_st = [o for s, o, _ in fl if s]
        clips = [num(by[m][o]["clip"]) for o in ids if o in by[m] and num(by[m][o]["clip"]) is not None]
        dinos = [num(by[m][o]["dino_vs_gt"]) for o in ids if o in by[m] and num(by[m][o].get("dino_vs_gt")) is not None]
        so_q = {q: f"{sum(s and o for s, o, _ in f[q].values()) / len(ids):.3f}" for q in (5.0, 25.0)}
        lines.append(f"| {m} | {len(ids)} | {sum(x for _, _, x in fl)} | {rate(st)} | {rate(on)} | **{rate(so)}** | "
                     f"{(sum(on_st) / len(on_st)) if on_st else float('nan'):.3f} ({sum(on_st)}/{len(on_st)}) | "
                     f"{so_q[5.0]} | {so_q[25.0]} | {sum(clips) / len(clips) if clips else float('nan'):.4f} | "
                     f"{sum(dinos) / len(dinos) if dinos else float('nan'):.4f} |")
    lines += ["", "| comparison (same captions) | stable AND on-prompt (+/−, p) | on-prompt (+/−, p) | Stable@1 (+/−, p) |",
              "|---|---|---|---|"]
    for ref in refs:
        for m in models:
            if m == ref:
                continue
            cells = []
            for i in (None, 1, 0):  # S∧O, on-prompt, stable
                def v(fl):
                    return (fl[0] and fl[1]) if i is None else fl[i]
                plus = sum(v(cache[m][o]) and not v(cache[ref][o]) for o in ids)
                minus = sum(v(cache[ref][o]) and not v(cache[m][o]) for o in ids)
                cells.append(f"+{plus}/−{minus}, p={sign_p(plus, minus):.3g}")
            lines.append(f"| {m} vs {ref} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        out = Path(a.out)
        if out.exists():
            sys.exit(f"{out} exists; not overwriting")
        out.write_text(text)


if __name__ == "__main__":
    main()
