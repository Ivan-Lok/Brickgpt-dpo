"""usage: python3 render.py <run dir>  -> <run dir>/compare.png (rows: rejected | chosen | LLM repair | GT)"""
import json, glob, sys, os, textwrap
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from brickrl.connectivity_guard import components
from pipeline import P
pal = ['#bfc5cc', '#9aa3ad', '#d4d8dc', '#aab2ba', '#c9ced3']
def draw(ax, bs, title, hl=set()):
    ax.set_axis_off(); ax.set_title(title, fontsize=7)
    if not bs: return
    g = {i for c in components(bs) if c['grounded'] for i in c['idx']}
    Z = max(b[4] for b in bs) + 1; S = max(20, Z); vox = np.zeros((20, 20, S), bool); col = np.empty((20, 20, S), object)
    for k, (h, w, x, y, z) in enumerate(bs):
        c = ('#1f6fe0' if k in hl else pal[k % 5]) if k in g else '#e0453a'
        vox[x:x + h, y:y + w, z] = True; col[x:x + h, y:y + w, z] = c
    ax.voxels(vox, facecolors=col, edgecolor='#444', linewidth=0.12); ax.set_box_aspect((1, 1, S / 20)); ax.view_init(22, -55)
run = sys.argv[1]; G = json.load(open(f"{run}/gurobi.json")) if os.path.exists(f"{run}/gurobi.json") else {}
files = sorted(f for f in glob.glob(f"{run}/*.json") if not f.endswith(('summary.json', 'gurobi.json')))
fig = plt.figure(figsize=(13, 3.2 * len(files) + 0.6))
for r_i, f in enumerate(files):
    r = json.load(open(f)); pb = P(r['prefix_txt']); g = G.get(str(r['id']), {})
    def st(n): return '' if not g.get(n) else (' | STABLE' if g[n]['stable'] else ' | unstable')
    for c_i, (name, t) in enumerate([('rejected (model)', r['rejected_txt']), ('chosen (model)', r['chosen_txt']), ('LLM repair', r['repair_txt'])]):
        c = P(t); ax = fig.add_subplot(len(files), 4, r_i * 4 + c_i + 1, projection='3d')
        key = name.split()[0].replace('LLM', 'repair')
        draw(ax, pb + c, f"{name} +{len(c)}{st(key)}" + ("\n" + "\n".join(textwrap.wrap(r['caption'], 44)[:2]) if c_i == 0 else ''), set(range(len(pb), len(pb) + len(c))))
    ax = fig.add_subplot(len(files), 4, r_i * 4 + 4, projection='3d'); gt = P(r['gt_txt']); draw(ax, gt, f"GT {len(gt)} bricks")
fig.suptitle(f"{os.path.basename(run)}: blue = continuation after the stable prefix, red = floating", fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.98)); plt.savefig(f"{run}/compare.png", dpi=95); print(f"{run}/compare.png")
