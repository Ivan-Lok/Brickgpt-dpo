"""Voxel renderer + sample sheets, same look as the BrickDPO poster sheets (AI-generated, Claude, 2026-12-02).
Pure CPU (matplotlib), no Blender. Red bricks = not connected to the ground (floating).

  from render_sheets import load_builds, load_prompts, sheet, closeup
  sheet(rows, cols, "out.png", "title")   # rows: [(label, caption, {col: brick_text or None})]
  closeup(brick_text, "one.png")           # 4 views of one build, poster resolution
"""
import ast, collections, glob, json, os, re, textwrap
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps

R = re.compile(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)")
PAL = colormaps["tab20"].colors

def parse(s): return [tuple(map(int, m.groups())) for m in R.finditer(s or "")]

def _cells_and_grounded(bs):
    cells = {}
    for i, (w, d, x, y, z) in enumerate(bs):
        for a in range(x, min(x + w, 20)):
            for b in range(y, min(y + d, 20)): cells[(a, b, z)] = i
    adj = collections.defaultdict(set)
    for (a, b, z), i in cells.items():
        j = cells.get((a, b, z + 1))
        if j is not None and j != i: adj[i].add(j); adj[j].add(i)
    seen = set(i for i, bb in enumerate(bs) if bb[4] == 0); st = list(seen)
    while st:
        i = st.pop()
        for j in adj[i]:
            if j not in seen: seen.add(j); st.append(j)
    return cells, seen

def draw(bs, ax, title="", elev=22, azim=-55, show_stats=True, stable=None):
    """stable: optional Gurobi label (bool) to print instead of the connectivity-only OK/float."""
    ax.set_axis_off()
    if not bs:
        ax.text2D(.5, .5, "(empty)", transform=ax.transAxes, ha="center"); ax.set_title(title, fontsize=7); return
    cells, seen = _cells_and_grounded(bs)
    H = max(max(b[4] for b in bs) + 1, 8)
    vox = np.zeros((20, 20, H), bool); col = np.empty((20, 20, H), object)
    for (a, b, z), i in cells.items():
        if z >= H: continue
        vox[a, b, z] = True
        if i not in seen: col[a, b, z] = (0.9, 0.05, 0.05, 1)
        else:
            c = PAL[(i * 7) % 20]; col[a, b, z] = (c[0] * .85 + .1, c[1] * .85 + .1, c[2] * .85 + .1, 1)
    ax.voxels(vox, facecolors=col, edgecolor=(0, 0, 0, .25), linewidth=.2)
    ax.set_xlim(0, 20); ax.set_ylim(0, 20); ax.set_zlim(0, max(H, 20)); ax.set_box_aspect((1, 1, max(H, 20) / 20))
    ax.view_init(elev=elev, azim=azim)
    nfl = len(bs) - len(seen); h = max(b[4] for b in bs) + 1
    if show_stats:
        if stable is None: st, ok = ("connected" if nfl == 0 else f"float {nfl}"), nfl == 0
        else: st, ok = ("stable" if stable else ("unstable" if nfl == 0 else f"float {nfl}")), stable
        ax.set_title(f"{title}\nn={len(bs)} h={h} {st}", fontsize=7, color="k" if ok else "firebrick")
    else:
        ax.set_title(title, fontsize=8)

def sheet(rows, cols, out, title="", labels=None, dpi=110):
    """rows: list of (label, caption, {col: brick_text or None}); labels: {(object_id or row idx, col): bool stable}."""
    n = len(cols) + 1
    fig = plt.figure(figsize=(2.2 * len(cols) + 2.2, 2.5 * len(rows)), dpi=dpi)
    if title: fig.suptitle(title, fontsize=11, y=0.995)
    for r, row in enumerate(rows):
        lab, cap, d = row[:3]; st = row[3] if len(row) > 3 else {}
        ax = fig.add_subplot(len(rows), n, r * n + 1); ax.set_axis_off()
        ax.text(0, .5, lab + "\n" + "\n".join(textwrap.wrap(cap, 34)[:7]), fontsize=6.5, va="center", transform=ax.transAxes)
        for c, cname in enumerate(cols):
            ax = fig.add_subplot(len(rows), n, r * n + c + 2, projection="3d")
            b = d.get(cname)
            if b is None:
                ax.set_axis_off(); ax.text2D(.5, .5, "not run", ha="center", transform=ax.transAxes, color="gray", fontsize=8)
                ax.set_title(cname, fontsize=7)
            else: draw(parse(b), ax, cname, stable=st.get(cname))
    plt.tight_layout(rect=(0, 0, 1, .985 if title else 1))
    fig.savefig(out); plt.close(fig)

VIEWS = [("front-left", 22, -55), ("front-right", 22, 35), ("back", 22, 145), ("top", 80, -90)]

def closeup(brick_text, out, title="", dpi=200):
    fig = plt.figure(figsize=(8, 2.4), dpi=dpi)
    for k, (name, e, a) in enumerate(VIEWS):
        ax = fig.add_subplot(1, 4, k + 1, projection="3d"); draw(parse(brick_text), ax, name, e, a, show_stats=False)
    if title: fig.suptitle(title, fontsize=9)
    plt.tight_layout(); fig.savefig(out); plt.close(fig)

def load_builds(d):
    """{object_id: row} from DIR/generated_dataset.json, or DIR/generations/*.json (partial runs)."""
    if os.path.exists(f"{d}/generated_dataset.json"):
        return {r["object_id"]: r for r in json.load(open(f"{d}/generated_dataset.json"))}
    return {json.load(open(f))["object_id"]: json.load(open(f)) for f in sorted(glob.glob(f"{d}/generations/*.json"))}

def load_labels(d):
    """{object_id: {"0": bool, "1e-06": bool}} from DIR/failures.json, or {} if absent."""
    p = f"{d}/failures.json"
    if not os.path.exists(p): return {}
    return {b["object_id"]: {"0": bool(b["stable@0"]), "1e-06": bool(b["stable@1e-06"])} for b in json.load(open(p))["builds"]}

def load_prompts(path, cats_jsonl=None):
    names = {}
    if cats_jsonl: names = {x["object_id"]: x["category_name"] for x in map(json.loads, open(cats_jsonl))}
    out = {}
    for e in json.load(open(path)):
        m = e["messages"]; m = ast.literal_eval(m) if isinstance(m, str) else m
        gt = next((x["content"] for x in reversed(m) if x["role"] == "assistant"), "")
        cat = names.get(e["object_id"]) or {"03001627": "chair", "04379243": "table"}.get(e["category_id"], e["category_id"])
        out[e["object_id"]] = dict(caption=e["caption"], category=cat, gt=gt)
    return out
