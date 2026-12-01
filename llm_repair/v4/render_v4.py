"""Comparison figure for v4 runs (AI-generated, Claude 2026-11-30). usage: python render_v4.py <res.json> <out.png>
Row per case: caption | GT | model build (grey prefix, orange above prefix, red floating) | picked repair (grey prefix, blue new) | numbers."""
import sys, json, os, textwrap
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pipeline import P
from brickrl.connectivity_guard import components


def draw(ax, bs, npref, new_col):
    ax.set_axis_off()
    if not bs: ax.text2D(.5, .5, 'none', ha='center', transform=ax.transAxes); return
    g = {i for c in components(bs) if c['grounded'] for i in c['idx']}
    Z = max(b[4] for b in bs) + 1; S = max(20, Z); v = np.zeros((20, 20, S), bool); col = np.empty((20, 20, S), object)
    for k, (h, w, x, y, z) in enumerate(bs):
        v[x:x + h, y:y + w, z] = True
        col[x:x + h, y:y + w, z] = '#e0453a' if k not in g else ('#b8bec5' if k < npref else new_col)
    ax.voxels(v, facecolors=col, edgecolor='#444', linewidth=0.1); ax.set_box_aspect((1, 1, S / 20)); ax.view_init(22, -55)


res = json.load(open(sys.argv[1]))['results']; n = len(res)
fig = plt.figure(figsize=(14, 3.1 * n))
for i, r in enumerate(res):
    gt, model, npref = P(r['gt_txt']), P(r['model_txt']), r['npref']; pk = r['pick']
    a = fig.add_subplot(n, 4, 4 * i + 1); a.set_axis_off()
    loops = ' '.join(('Y' if l['ok'] else 'n') + str(len(l['rounds'])) for l in r['loops'])
    t = textwrap.fill(r['caption'], 42) + f"\n\nprefix {npref}/{len(model)} bricks\nloops (ok+rounds): {loops}"
    if pk:
        m = pk['m']; t += (f"\nGT-IoU model {m['model_gt_iou']} -> repair {m['gt_iou']}\nedit {m['edit']} (kept {m['kept_model_cells']})"
                           f"\nsmall {m['model_small_share']} -> {m['small_share']}, holes {m['top_holes']}\nGurobi max {pk['gurobi']['max_score']}"
                           f"\nvision blind {pk['vision']['blind']} parts {''.join(pk['vision']['parts'].values())}")
    else: t += "\nNO stable+vision-ok repair"
    a.text(0, 1, t, va='top', fontsize=8, family='monospace')
    for j, (bs, np_, c, title) in enumerate([(gt, 0, '#9aa3ad', 'GT'), (model, npref, '#f0a040', 'model build'),
                                             (P(pk['txt']) if pk else [], npref, '#6b95cc', 'v4 repair')]):
        ax = fig.add_subplot(n, 4, 4 * i + 2 + j, projection='3d'); draw(ax, bs, np_ if j else 10 ** 6, c); ax.set_title(title, fontsize=9)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=75); print('->', sys.argv[2])
