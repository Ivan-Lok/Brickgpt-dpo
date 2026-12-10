"""Poster method figure: rollback-prefix pairs + LD-DPO (main model LD-72). Run: python3 make_method_fig.py"""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
fig = plt.figure(figsize=(20, 8.6), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 43); ax.axis("off")

ax.text(50, 40.6, "Rollback-prefix LD-DPO: turn BrickGPT's own rollbacks into preference pairs",
        ha="center", va="center", fontsize=27, weight="bold")
ax.text(50, 37.6, "no new labels, no RL, no reward model; physics check (Gurobi) is the only teacher",
        ha="center", va="center", fontsize=19, color="#444")

boxes = [
    ("#eef1f6", "1. Train captions", "chairs + tables\n(BrickGPT train split)"),
    ("#e6f2fb", "2. SFT samples", "BrickGPT SFT builds\nbrick by brick\n(rollback ON)"),
    ("#fdf6e3", "3. Gurobi check", "stability check →\nrollback at first\nunstable brick"),
    ("#eaf6ec", "4. Prefix pair", "shared prefix P\nchosen: stable\nrejected: rolled-back\n284 pairs"),
    ("#fdecea", "5. LD-DPO (LoRA)", "β = 0.1, α = 0.5\n72 steps (4 epochs)\n→ main model LD-72"),
]
W, H, Y, gap = 17.4, 16.5, 17.5, 2.25
x0 = (100 - (5 * W + 4 * gap)) / 2
for i, (c, head, body) in enumerate(boxes):
    x = x0 + i * (W + gap)
    edge = "#c0392b" if i == 4 else "#555"
    ax.add_patch(FancyBboxPatch((x, Y), W, H, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=c, ec=edge, lw=3.2 if i == 4 else 2))
    ax.text(x + W / 2, Y + H - 2.4, head, ha="center", va="center", fontsize=21, weight="bold")
    ax.text(x + W / 2, Y + (H - 4.2) / 2, body, ha="center", va="center", fontsize=18.5, linespacing=1.35)
    if i < 4:
        ax.add_patch(FancyArrowPatch((x + W + 0.25, Y + H / 2), (x + W + gap - 0.25, Y + H / 2),
                                     arrowstyle="-|>", mutation_scale=30, lw=2.6, color="#333"))

# LD-DPO formula strip
ax.add_patch(FancyBboxPatch((x0, 8.9), 5 * W + 4 * gap, 6.2, boxstyle="round,pad=0.25,rounding_size=0.8",
                            fc="#fff7f5", ec="#c0392b", lw=2))
ax.text(x0 + 1.2, 13.4, "LD-DPO (length-desensitized DPO):", ha="left", va="center", fontsize=19.5, weight="bold", color="#c0392b")
ax.text(x0 + 1.2, 10.6,
        r"$\log\pi(y)=\sum_{t\leq \ell}\log\pi(y_t)\;+\;\alpha\sum_{t>\ell}\log\pi(y_t),\quad \ell=\min(|y_w|,|y_l|)$",
        ha="left", va="center", fontsize=21)
ax.text(x0 + 5 * W + 4 * gap - 1.2, 11.9,
        "tokens past the shorter answer count\nonly α = 0.5 → loss is less driven by\nlength (chosen ≈57 vs rejected ≈71 bricks)",
        ha="right", va="center", fontsize=17, color="#333", linespacing=1.3)

# eval line
ax.add_patch(FancyBboxPatch((x0 + 6, 1.6), 5 * W + 4 * gap - 12, 5.0, boxstyle="round,pad=0.25,rounding_size=0.8",
                            fc="white", ec="#c0392b", lw=2))
ax.text(50, 5.2, "Eval: 1 sample per caption, rollback OFF → Stable@1 (Gurobi tol 0 / 1e-6), fill / dense rate",
        ha="center", va="center", fontsize=18.5)
ax.text(50, 2.9, "dev131 (chair + table)   ·   devcat (201 captions, 19 categories never seen in training)",
        ha="center", va="center", fontsize=18.5, color="#333")

for ext in ("png", "pdf", "svg"):
    fig.savefig(f"{OUT}/method_ld_dpo.{ext}", facecolor="white")
print("saved", OUT)
