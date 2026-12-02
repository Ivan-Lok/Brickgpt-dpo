"""Poster tables + figures (AI-generated, Claude, 2026-12-02). CPU only, reads existing builds + Gurobi labels.
Re-run after the Controller drops new labels: edit ARMS paths (failures.json next to generated_dataset.json) and run
  python make_poster.py            # from poster/code/
Outputs -> poster/ : T1_headline.md/.csv, F1_devcat_per_category_tol{0,1e-6}.png, F2_stable_vs_dense.png,
T2_fill_controlled.md, F3_sample_sheet_devcat.png, F4_rewards_vs_steps.png
Metrics = score_builds.py definitions (dense = fill > GT fill + .1, S&ND = stable and not dense)."""
import json, os, sys, glob, random, collections, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import score_builds as SB
import render_sheets as RS
P = os.path.dirname(HERE); D = f"{P}/data"; N = os.path.dirname(P) + "/notes"
TOLS = SB.TOLS

# key, label, loss, train pairs, steps, sampler, dev131 dir, devcat dir, notes
ARMS = [
    ("sft", "SFT", "— (BrickGPT SFT)", "—", 0, "upstream", f"{N}/fvb_full/dev131_sft", f"{N}/devcat/sft", ""),
    ("ep2", "ep2", "DPO (β .1)", "284 prefix (chair/table)", 36, "upstream", f"{N}/fvb_full/dev131_ep2", None, "devcat not run"),
    ("ep4", "ep4", "DPO (β .1)", "284 prefix (chair/table)", 72, "upstream", f"{N}/fvb_full/dev131_ep4", None, "devcat not run"),
    ("ld36", "LD-36", "LD-DPO (β .1, α .5)", "284 prefix (chair/table)", 36, "fast", f"{N}/fvb_full/dev131_ld_prefix_36", f"{N}/devcat/ld_prefix_36", ""),
    ("ld72", "LD-72", "LD-DPO (β .1, α .5)", "284 prefix (chair/table)", 72, "fast", f"{N}/fvb_full/dev131_ld_prefix_72", f"{N}/devcat/ld_prefix_72", "main model"),
    ("m1", "M1", "LD-DPO (β .1, α .5)", "470 multi-cat", 120, "fast", None, f"{N}/devcat/mc_m1", "dev131 not run"),
    ("m2", "M2", "LD-DPO (β .1, α .5)", "754 union", 192, "fast", None, f"{N}/devcat/mc_m2", "dev131 stopped 36/131"),
    ("m272", "M2-72", "LD-DPO (β .1, α .5)", "754 union", 72, "fast", "PENDING", f"{N}/devcat/mc_m2_ck72", "step-72 ckpt of the 192-step M2 run; dev131 not run"),
]
COLOR = {"sft": "#9c9c9c", "ep2": "#84b9f3", "ep4": "#257de0", "ld36": "#f2a600", "ld72": "#f47230",
         "m1": "#00b894", "m2": "#6a4ce2", "m272": "#ee7fac"}
PROMPTS = {"dev131": f"{D}/dev131_eval.json", "devcat": f"{D}/devcat_eval.json"}
CATS = {x["object_id"]: x["category_name"] for x in map(json.loads, open(f"{D}/devcat.jsonl"))}

def prep_m272():  # one-file generated_dataset from S3 copy (data/devcat_m272_gen.json); labels added later as failures.json
    assert os.path.exists(f"{D}/m272_devcat/generated_dataset.json")

def score(d, ds):
    """rows with Gurobi labels if failures.json exists, else stable=None (non-Gurobi metrics still computed)."""
    if not d or d == "PENDING" or not os.path.exists(f"{d}/generated_dataset.json"): return None, False
    lab = os.path.exists(f"{d}/failures.json")
    if lab: return SB.score(d, PROMPTS[ds]), True
    import tempfile; fake = tempfile.mkdtemp(); os.makedirs(fake, exist_ok=True)
    gen = json.load(open(f"{d}/generated_dataset.json"))
    json.dump({"builds": [{"object_id": r["object_id"], "stable@0": False, "stable@1e-06": False} for r in gen]}, open(f"{fake}/failures.json", "w"))
    os.symlink(f"{d}/generated_dataset.json", f"{fake}/generated_dataset.json")
    rows = SB.score(fake, PROMPTS[ds])
    for r in rows:
        for t in TOLS: r[f"stable@{t}"] = None; r[f"snd@{t}"] = None
    return rows, False

def pf(p): return "<1e-4" if p < 1e-4 else f"{p:.2g}"
def f3(x): return "—" if x is None else f"{x:.3f}".lstrip("0") if x < 1 else f"{x:.2f}"

def main():
    prep_m272()
    R = {ds: {} for ds in PROMPTS}; LAB = {ds: {} for ds in PROMPTS}
    for k, *_r in ARMS:
        a = dict(zip(["label", "loss", "pairs", "steps", "sampler", "dev131", "devcat", "note"], _r))
        for ds in PROMPTS:
            R[ds][k], LAB[ds][k] = score(a[ds], ds)
    # ---------- T1 headline ----------
    lines, csvrows = [], []
    for ds in ("dev131", "devcat"):
        ref = R[ds]["ep2" if ds == "dev131" else "sft"]
        lines += [f"\n### {ds} (n={len(ref)} captions; {'chair+table' if ds == 'dev131' else 'multi-category'})\n",
                  "| model | loss | train pairs | steps | n | Stable@1 tol0 | Stable@1 tol1e-6 | S&ND tol0 | S&ND 1e-6 | dense | fill (GT) | #bricks | float | McNemar p vs " + ("ep2" if ds == "dev131" else "SFT") + " (0 / 1e-6) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, label, loss, pairs, steps, samp, *_ in ARMS:
            rows = R[ds][k]; note = dict((a[0], a[8]) for a in ARMS)[k]
            star = "*" if samp == "fast" else ""
            if rows is None:
                lines.append(f"| {label}{star} | {loss} | {pairs} | {steps} | — | " + " | ".join(["—"] * 9) + f" | {note or 'not run'} |"); continue
            labeled = LAB[ds][k]
            if labeled:
                s = SB.summarize(rows, ref if rows is not ref else None)
            else:
                s = SB.summarize([{**r, **{f"stable@{t}": False for t in TOLS}, **{f"snd@{t}": False for t in TOLS}} for r in rows])
            g = lambda key: s[key] if labeled else None
            mc = (f"{pf(s['mcnemar@0']['p'])} / {pf(s['mcnemar@1e-06']['p'])}" if labeled and "mcnemar@0" in s else "ref" if rows is ref else "PENDING labels")
            part = "" if s["n"] == len(ref) else f" (partial {s['n']}/{len(ref)})"
            lines.append(f"| {label}{star} | {loss} | {pairs} | {steps} | {s['n']}{part} | {f3(g('stable@0'))} | {f3(g('stable@1e-06'))} | {f3(g('snd@0'))} | {f3(g('snd@1e-06'))} | "
                         f"{f3(s['dense'])} | {f3(s['fill'])} ({f3(s['gt_fill'])}) | {s['n_bricks']} | {f3(s['floating'])} | {mc} |")
            csvrows.append(dict(set=ds, model=label, loss=loss, pairs=pairs, steps=steps, sampler=samp, n=s["n"],
                                **{k2: (s[k2] if labeled else None) for k2 in ("stable@0", "stable@1e-06", "snd@0", "snd@1e-06")},
                                dense=s["dense"], fill=s["fill"], gt_fill=s["gt_fill"], n_bricks=s["n_bricks"], floating=s["floating"], labels="gurobi" if labeled else "PENDING"))
    hdr = ("# T1 Headline results (Stable@1, one sample per caption, seed 42, rollback OFF)\n\n"
           "Stable@1 = Gurobi-stable build on the first sample, at force tolerance 0 and 1e-6. S&ND = stable AND not dense. dense = fill > GT fill + 0.1. "
           "float = has a brick component not connected to the ground. * = fast_fp32 sampler (same algorithm, report-only); others upstream sampler. "
           "β = DPO beta, α = LD-DPO ld_alpha. All DPO arms: LoRA r32 q/v on BrickGPT SFT, lr 2e-4, eff. batch 16, seed 0, single seed. "
           "**Not run**: M2-72 dev131. M1 dev131 not run, M2 dev131 stopped at 36/131. "
           "Fill these by putting failures.json into the M2-72 dirs and re-running code/make_poster.py.\n")
    open(f"{P}/T1_headline.md", "w").write(hdr + "\n".join(lines) + "\n")
    pd.DataFrame(csvrows).to_csv(f"{P}/T1_headline.csv", index=False)
    print(hdr + "\n".join(lines))

    # ---------- F1 devcat per category ----------
    dc = [k for k, *_ in ARMS if R["devcat"][k] is not None]
    cats = sorted({CATS[r["object_id"]] for r in R["devcat"]["sft"]})
    lbl = {a[0]: a[1] for a in ARMS}
    for t in TOLS:
        arms = [k for k in dc if LAB["devcat"][k]]
        fig, ax = plt.subplots(figsize=(14, 5.2), dpi=150)
        W = .8 / len(arms); x = np.arange(len(cats) + 1)
        for i, k in enumerate(arms):
            by = collections.defaultdict(list)
            for r in R["devcat"][k]: by[CATS[r["object_id"]]].append(r[f"stable@{t}"]); by["ALL"].append(r[f"stable@{t}"])
            v = [np.mean(by[c]) for c in ["ALL"] + cats]
            ax.bar(x - .4 + W * (i + .5), v, W * .9, color=COLOR[k], label=lbl[k] + ("  (main)" if k == "ld72" else ""))
        ncat = collections.Counter(CATS[r["object_id"]] for r in R["devcat"]["sft"])
        ax.set_xticks(x, [f"ALL\n(n={len(R['devcat']['sft'])})"] + [f"{c}\n({ncat[c]})" for c in cats], fontsize=7.5, rotation=0)
        ax.axvline(.5, color="#bbb", lw=.8); ax.set_ylim(0, 1); ax.set_ylabel(f"Stable@1 (tol {t})")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=.6); ax.set_axisbelow(True)
        ax.set_title(f"devcat per-category Stable@1 (tol {t}); M2-72 omitted until Gurobi labels land", fontsize=10, loc="left")
        ax.legend(ncol=len(arms), fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.0))
        plt.tight_layout(); fig.savefig(f"{P}/F1_devcat_per_category_tol{t}.png"); plt.close(fig)

    # ---------- F2 stable vs dense scatter ----------
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3), dpi=150)
    for ax, ds in zip(axs, ("dev131", "devcat")):
        for k, *_ in ARMS:
            rows = R[ds][k]
            if rows is None: continue
            d = np.mean([r["dense"] for r in rows])
            if LAB[ds][k]:
                s0 = np.mean([r["stable@0"] for r in rows]); s6 = np.mean([r["stable@1e-06"] for r in rows])
                ax.plot([d, d], [s0, s6], color=COLOR[k], lw=1.5, alpha=.6)
                ax.scatter(d, s0, s=70, color=COLOR[k], edgecolor="white", lw=1.5, zorder=3)
                ax.scatter(d, s6, s=70, facecolor="white", edgecolor=COLOR[k], lw=1.8, zorder=3)
                off = {("devcat", "ld36"): (-34, 0), ("devcat", "ld72"): (8, 0), ("devcat", "m2"): (8, 0), ("devcat", "m1"): (8, -8)}.get((ds, k))
                if off: ax.annotate(lbl[k], (d, s6), xytext=off, textcoords="offset points", fontsize=8, va="center")
                else: ax.annotate(lbl[k], (d, s0), xytext=(6, -10), textcoords="offset points", fontsize=8)
            else:
                ax.axvline(d, color=COLOR[k], ls=":", lw=1.2); ax.text(d, .03, f" {lbl[k]}\n (labels\n pending)", fontsize=7, color="#555")
        ax.set_xlabel("dense rate (fill > GT fill + 0.1)"); ax.set_ylabel("Stable@1"); ax.set_title(ds, loc="left", fontsize=10)
        ax.set_xlim(0, .6); ax.set_ylim(0, .85); ax.grid(color="#e5e5e5", lw=.6)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[0].scatter([], [], color="k", label="tol 0"); axs[0].scatter([], [], facecolor="white", edgecolor="k", label="tol 1e-6")
    axs[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Stability gain vs densification (up-and-left is better)", fontsize=11, x=.02, ha="left")
    plt.tight_layout(); fig.savefig(f"{P}/F2_stable_vs_dense.png"); plt.close(fig)

    # ---------- F3 sample sheet (devcat, one random caption per category, seed 0; not cherry-picked) ----------
    cols = ["GT", "SFT", "LD-72", "M2-72"]; src = {"SFT": "sft", "LD-72": "ld72", "M2-72": "m272"}
    by = {k: {r["object_id"]: r for r in json.load(open(f"{dict((a[0], a[7]) for a in ARMS)[k]}/generated_dataset.json"))} for k in src.values()}
    labs = {k: RS.load_labels(dict((a[0], a[7]) for a in ARMS)[k]) for k in src.values()}
    pr = RS.load_prompts(PROMPTS["devcat"], f"{D}/devcat.jsonl")
    rng = random.Random(0); percat = collections.defaultdict(list)
    for o in sorted(by["sft"]):
        if all(o in by[k] for k in src.values()): percat[CATS[o]].append(o)
    pick = [rng.choice(percat[c]) for c in sorted(percat)]
    rng.shuffle(pick); pick = sorted(pick[:10], key=lambda o: CATS[o])
    for part, chunk in (("a", pick[:5]), ("b", pick[5:10])):
        rows = []
        for o in chunk:
            d = {"GT": pr[o]["gt"]}; st = {"GT": None}
            for c, k in src.items(): d[c] = by[k][o]["output"]; st[c] = labs[k].get(o, {}).get("0")
            rows.append((pr[o]["category"], pr[o]["caption"], d, st))
        RS.sheet(rows, cols, f"{P}/F3_sample_sheet_devcat_{part}.png",
                 "devcat samples (random caption per category, seed 0). Title colour: stable (tol 0) / red = unstable or floating. Not cherry-picked.", dpi=130)

    # ---------- F4 rewards vs steps ----------
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), dpi=150)
    for k, f in (("ld36", "ld36"), ("ld72", "ld72"), ("m1", "m1"), ("m2", "m2")):
        lh = pd.DataFrame(json.load(open(f"{D}/ts_{f}.json"))["log_history"]).dropna(subset=["rewards/margins"])
        sm = lambda c: lh[c].rolling(8, min_periods=1).mean()
        for ax, c in zip(axs, ("rewards/chosen", "rewards/rejected", "rewards/margins")):
            ax.plot(lh.step, sm(c), color=COLOR[k], lw=2, label=lbl[k])
    m2 = pd.DataFrame(json.load(open(f"{D}/ts_m2.json"))["log_history"]).dropna(subset=["rewards/margins"])
    for ax, c in zip(axs, ("rewards/chosen", "rewards/rejected", "rewards/margins")):
        v = m2[c].rolling(8, min_periods=1).mean()[m2.step == 72].iloc[0]
        ax.scatter([72], [v], s=60, color=COLOR["m272"], edgecolor="white", lw=1.5, zorder=4, label="M2-72 (ckpt)")
        ax.set_title(c + " (8-step mean)", fontsize=9, loc="left"); ax.set_xlabel("optimizer step (16 pairs/step)")
        ax.axhline(0, color="#999", lw=.7); ax.grid(color="#e5e5e5", lw=.6)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[2].legend(fontsize=8, frameon=False)
    fig.suptitle("LD-DPO training rewards (β·log-ratio vs SFT reference). ep2/ep4 logs not on S3.", fontsize=10, x=.02, ha="left")
    plt.tight_layout(); fig.savefig(f"{P}/F4_rewards_vs_steps.png"); plt.close(fig)
    json.dump({ds: {k: (LAB[ds][k], None if R[ds][k] is None else len(R[ds][k])) for k in R[ds]} for ds in R}, open(f"{P}/_status.json", "w"), indent=1)
    return R, LAB

if __name__ == "__main__":
    R, LAB = main()
    import fillctl_poster; fillctl_poster.run(R, LAB, ARMS, P)
