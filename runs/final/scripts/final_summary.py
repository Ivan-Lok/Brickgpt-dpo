"""Final-run summary (AI-generated, 2026-11-28; see AI_USE_LOG.md).
Builds on brickrl.classify_failures (runs/final/<model>/failures.json: per-build records, strata by GT size, exact McNemar
vs SFT on "any floating" and on Stable@1 at tol 0 / 1e-6) and adds, per model vs SFT, paired by object_id:
  floating bricks/build : mean difference (model - SFT), Wilcoxon signed-rank (zeros dropped, normal approximation with tie
                          and continuity correction) and a paired bootstrap 95% CI (10k resamples, seed 42)
  bricks/build          : mean difference + paired bootstrap 95% CI (does a change in floating bricks just track build length?)
  Wilson 95% CIs for Stable@1 at tol 0 (= upstream BrickStructure.is_stable) and tol 1e-6
plus the same paired tests for local_m5 vs the shuffled-label control, and the training logp table (train_logp.json).
Writes <root>/summary.json and <root>/summary_table.md.
Usage: python final_summary.py --root runs/final --models sft local_m5 shuffled prefix seq
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def mcnemar_exact(improved: int, worsened: int) -> float:
    n = improved + worsened
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(improved, worsened) + 1)) / 2 ** n)


def wilcoxon(d: list[float]) -> dict:
    d = [x for x in d if x != 0]
    n = len(d)
    if n == 0:
        return dict(n_nonzero=0, W_plus=0.0, z=0.0, p=1.0)
    absd = sorted((abs(x), i) for i, x in enumerate(d))
    ranks = [0.0] * n
    i = 0
    ties = 0.0
    while i < n:
        j = i
        while j + 1 < n and absd[j + 1][0] == absd[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[absd[k][1]] = r
        t = j - i + 1
        ties += t ** 3 - t
        i = j + 1
    wp = sum(r for r, x in zip(ranks, d) if x > 0)
    mu = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - ties / 48
    z = 0.0 if var <= 0 or wp == mu else (wp - mu - 0.5 * math.copysign(1, wp - mu)) / math.sqrt(var)
    return dict(n_nonzero=n, W_plus=wp, z=round(z, 3), p=math.erfc(abs(z) / math.sqrt(2)))


def bootstrap_ci(d: list[float], n_boot: int = 10000, seed: int = 42) -> list[float] | None:
    if not d:
        return None
    arr = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def paired(model: list[dict], base: list[dict], tols=("0", "1e-06")) -> dict:
    """model vs base on the same prompts. improved = base bad & model good."""
    a = {b["object_id"]: b for b in model}
    b = {x["object_id"]: x for x in base}
    ids = sorted(set(a) & set(b))
    out = dict(n_paired=len(ids))
    for key, bad in [("floating", True)] + [(f"stable@{t}", False) for t in tols]:
        imp = sum(bool(b[i][key]) == bad and bool(a[i][key]) != bad for i in ids)
        wor = sum(bool(b[i][key]) != bad and bool(a[i][key]) == bad for i in ids)
        out[key] = dict(improved=imp, worsened=wor, mcnemar_p=mcnemar_exact(imp, wor))
    dfl = [a[i]["floating_bricks"] - b[i]["floating_bricks"] for i in ids]
    dnb = [a[i]["n_bricks"] - b[i]["n_bricks"] for i in ids]
    out["floating_bricks"] = dict(mean_diff=round(float(np.mean(dfl)), 3) if dfl else None, wilcoxon=wilcoxon(dfl),
                                  boot95=bootstrap_ci(dfl))
    out["n_bricks"] = dict(mean_diff=round(float(np.mean(dnb)), 2) if dnb else None, boot95=bootstrap_ci(dnb))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/final")
    ap.add_argument("--models", nargs="+", default=["sft", "local_m5", "shuffled", "prefix", "seq"])
    ap.add_argument("--notes", nargs="*", default=[], help="free-text notes stored in summary.json and the table")
    args = ap.parse_args()
    root = Path(args.root)
    per = {m: json.load(open(root / m / "failures.json")) for m in args.models if (root / m / "failures.json").exists()}
    train = json.load(open(root / "train_logp.json")) if (root / "train_logp.json").exists() else {}
    cutoff = next(iter(per.values()))["args"]["cutoff"] if per else None
    out = dict(cutoff_gt_bricks=cutoff, notes=args.notes, models={}, vs_sft={}, local_m5_vs_shuffled=None, train=train)
    for m, r in per.items():
        bs = r["builds"]
        n = len(bs)
        k0, k6 = sum(bool(b["stable@0"]) for b in bs), sum(bool(b["stable@1e-06"]) for b in bs)
        out["models"][m] = dict(n=n, stable_at1_tol0=k0, stable_at1_tol0_wilson95=wilson(k0, n), stable_at1_tol1e6=k6,
                                stable_at1_tol1e6_wilson95=wilson(k6, n), n_collision=sum(bool(b.get("collision")) for b in bs),
                                strata=r["summary"])
        if m != "sft" and "sft" in per:
            out["vs_sft"][m] = paired(bs, per["sft"]["builds"])
            out["vs_sft"][m]["classify_failures_mcnemar"] = r.get("paired_vs_baseline")
    if "local_m5" in per and "shuffled" in per:
        out["local_m5_vs_shuffled"] = paired(per["local_m5"]["builds"], per["shuffled"]["builds"])
    json.dump(out, open(root / "summary.json", "w"), indent=1)

    small, big = f"small_gt<={cutoff}", f"big_gt>{cutoff}"
    L = ["## Eval: 131 table+chair prompts, rejection sampling, rollback OFF, seed 42", "",
         "| model | n | Stable@1 tol 0 [95% CI] | Stable@1 tol 1e-6 | stable / floating / physics / empty (tol 0) | "
         "floating bricks/build | bricks/build | vs SFT: Stable@1 tol 0 (+/−, McNemar p) | floating rate (+/−, McNemar p) | "
         "Δ floating bricks/build [95% CI], Wilcoxon p | Δ bricks/build [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in args.models:
        if m not in out["models"]:
            continue
        s, a = out["models"][m], out["models"][m]["strata"]["all"]
        v = out["vs_sft"].get(m)
        if v and v["n_paired"] and v["floating_bricks"]["boot95"]:
            vs = (f"+{v['stable@0']['improved']}/−{v['stable@0']['worsened']}, p={v['stable@0']['mcnemar_p']:.3g}",
                  f"+{v['floating']['improved']}/−{v['floating']['worsened']}, p={v['floating']['mcnemar_p']:.3g}",
                  f"{v['floating_bricks']['mean_diff']:+.2f} [{v['floating_bricks']['boot95'][0]:+.2f}, "
                  f"{v['floating_bricks']['boot95'][1]:+.2f}], p={v['floating_bricks']['wilcoxon']['p']:.3g}",
                  f"{v['n_bricks']['mean_diff']:+.1f} [{v['n_bricks']['boot95'][0]:+.1f}, {v['n_bricks']['boot95'][1]:+.1f}]")
        else:
            vs = ("—",) * 4
        L.append(f"| {m} | {s['n']} | {s['stable_at1_tol0'] / max(1, s['n']):.3f} [{s['stable_at1_tol0_wilson95'][0]:.3f}, "
                 f"{s['stable_at1_tol0_wilson95'][1]:.3f}] | {s['stable_at1_tol1e6'] / max(1, s['n']):.3f} | "
                 f"{a['stable@0']:.2f} / {a['floating@0']:.2f} / {a['physics@0']:.2f} / {a['empty@0']:.2f} | "
                 f"{a['floating_bricks_mean']:.2f} | {a['n_bricks_mean']:.1f} | " + " | ".join(vs) + " |")
    L += ["", "\"+/−\" = prompts the model fixed / broke relative to SFT (improved = SFT failed and the model passed).",
          "Floating = the build has an ungrounded component (brickrl.connectivity_guard.components); physics = connected but"
          " Gurobi-unstable. Tol 0 = upstream is_stable (checked: 50/50 builds agree on rs_first50_s42).", ""]
    if args.notes:
        L += ["Notes:"] + [f"- {x}" for x in args.notes] + [""]
    c = out["local_m5_vs_shuffled"]
    if c and c["n_paired"] and c["floating_bricks"]["boot95"]:
        L += [f"local_m5 vs shuffled control (paired, n={c['n_paired']}): Stable@1 tol 0 +{c['stable@0']['improved']}/"
              f"−{c['stable@0']['worsened']} (p={c['stable@0']['mcnemar_p']:.3g}); floating rate +{c['floating']['improved']}/"
              f"−{c['floating']['worsened']} (p={c['floating']['mcnemar_p']:.3g}); Δ floating bricks/build "
              f"{c['floating_bricks']['mean_diff']:+.2f} [{c['floating_bricks']['boot95'][0]:+.2f}, "
              f"{c['floating_bricks']['boot95'][1]:+.2f}], Wilcoxon p={c['floating_bricks']['wilcoxon']['p']:.3g}", ""]
    L += [f"## By GT size (cutoff = GT median {cutoff} bricks)", "",
          "| model | ≤ cutoff: n | Stable@1 tol 0 | floating rate | floating bricks/build | > cutoff: n | Stable@1 tol 0 | "
          "floating rate | floating bricks/build |", "|---|---|---|---|---|---|---|---|---|"]
    for m in args.models:
        if m not in out["models"]:
            continue
        st = out["models"][m]["strata"]
        cells = []
        for k in (small, big):
            x = st.get(k)
            cells += ["—"] * 4 if not x else [str(x["n"]), f"{x['stable@0']:.3f}", f"{x['floating_rate']:.3f}",
                                              f"{x['floating_bricks_mean']:.2f}"]
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    if train:
        L += ["", "## Training (last epoch, TRL logs; Δlogp per brick vs the SFT reference)", "",
              "| model | pairs | last-epoch loss | acc | margin | Δlogp chosen/brick | Δlogp rejected/brick | R2 flag | lr |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m, t in train.items():
            L.append(f"| {m} | {t['n_pairs']} | {t['last_epoch_loss']:.4f} | {t['last_epoch_acc']:.3f} | "
                     f"{t['last_epoch_margin']:.4f} | {t['dlogp_chosen_per_brick']:+.4f} | {t['dlogp_rejected_per_brick']:+.4f} | "
                     f"{'YES' if t['r2_flag'] else 'no'} | 2e-4 ({t['lr_note']}) |")
    (root / "summary_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
