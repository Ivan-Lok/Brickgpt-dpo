import json, random, re, numpy as np, textwrap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pairs = [json.loads(l) for l in open("pilot_out/fvb_pilot_pairs_j4.jsonl")]
rng = random.Random(20261201); sel = rng.sample(pairs, 8)
def parse(t): return [tuple(map(int, m.groups())) for l in t.strip().splitlines() if (m := re.match(r"(\d+)x(\d+) \((-?\d+),(-?\d+),(-?\d+)\)", l.strip()))]
def grid(pre, suf):
    B = [(b, 0) for b in parse(pre)] + [(b, 1) for b in parse(suf)]
    xs = [b[2] for (b, _) in B]; ys = [b[3] for (b, _) in B]; zs = [b[4] for (b, _) in B]
    X = max(b[2] + b[0] for (b, _) in B) - min(xs); Y = max(b[3] + b[1] for (b, _) in B) - min(ys); Z = max(zs) - min(zs) + 1
    g = np.zeros((X, Y, Z), bool); col = np.empty((X, Y, Z), object)
    for (dx, dy, x, y, z), k in B:
        g[x - min(xs):x - min(xs) + dx, y - min(ys):y - min(ys) + dy, z - min(zs)] = True
        col[x - min(xs):x - min(xs) + dx, y - min(ys):y - min(ys) + dy, z - min(zs)] = "#9aa0a6" if k == 0 else "#d9a520"
    return g, col
fig = plt.figure(figsize=(10, 24), dpi=100)
gs = fig.add_gridspec(16, 2, height_ratios=[0.22, 1] * 8, hspace=0.02, wspace=0.0, left=0.01, right=0.99, top=0.995, bottom=0.005)
for i, p in enumerate(sel):
    tx = fig.add_subplot(gs[2 * i, :]); tx.axis("off")
    tx.text(0.5, 0.3, f"[{p['pair_id'][4:24]}] {p['cut_type']}/{'table' if p['category'].endswith('243') else 'chair'} class={p['prefix_class']} prefix={p['prefix_len']} grey | " + textwrap.shorten(p['caption'], 80), ha="center", fontsize=8, weight="bold")
    for j, (lab, suf) in enumerate((("CHOSEN", p["chosen_txt"]), ("REJECTED", p["rejected_txt"]))):
        ax = fig.add_subplot(gs[2 * i + 1, j], projection="3d")
        g, col = grid(p["prefix_txt"], suf); S = max(g.shape)
        ax.voxels(g, facecolors=col, edgecolor="#444", linewidth=0.1); ax.set_xlim(0, S); ax.set_ylim(0, S); ax.set_zlim(0, S); ax.set_box_aspect((1, 1, 1)); ax.view_init(25, -55); ax.set_axis_off()
        nf = p["n_full_w"] if j == 0 else p["n_full_l"]; H = p["H_w"] if j == 0 else p["H_l"]
        extra = f"DSG {p['chosen_dsg_status']}" if j == 0 else f"{p['rejected_reason']} (stop={p['rejected_stop']})"
        ax.set_title(f"{lab} | {nf} bricks, H={H} | {extra}", fontsize=8, y=0.9)
fig.savefig("pilot_out/contact_sheet_8pairs.png", dpi=100); print([s["pair_id"] for s in sel])
