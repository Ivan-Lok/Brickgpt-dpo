# Poster-ready figures for TEAM_UPDATE (AI-generated, Claude, 2026-12-01). Data: S3 failures.json / generated_dataset.json per arm.
import json, re, math, os, sys, textwrap
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
sys.path.insert(0, '/tmp/claude-0/gal'); D = '/tmp/claude-0/gal/dl/'; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
PAT = re.compile(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)")
parse = lambda t: [tuple(map(int, m.groups())) for m in PAT.finditer(t or "")]
ARMS = ['sft', 'ep2', 'ep4', 'fvb', 'fill', 'rft']
NAME = {'sft': 'BrickGPT SFT', 'ep2': 'Prefix-DPO ep2', 'ep4': 'Prefix-DPO ep4', 'fvb': 'FVB', 'fill': 'FVB fill-bal', 'rft': 'RFT-nd v3_hi', 'h2': 'stab-h2'}
gen = {a: {x['object_id']: x for x in json.load(open(D + f'{a}_gen.json'))} for a in ARMS}
fb = {a: {b['object_id']: b for b in json.load(open(D + f'{a}_failures.json'))['builds']} for a in ARMS}
ids = sorted(gen['ep2']); N = len(ids)
def gt_txt(e): return next((x['content'] for x in reversed(e['messages']) if x['role'] == 'assistant'), '')
def grid(bs):
    Z = max(b[4] for b in bs) + 1; g = np.zeros((20, 20, Z), bool)
    for h, w, x, y, z in bs: g[x:x + h, y:y + w, z] = True
    return g
def fill(bs):
    g = grid(bs); xs, ys, zs = np.where(g); return g.sum() / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1) * (np.ptp(zs) + 1))
GF = {i: fill(parse(gt_txt(gen['ep2'][i]))) for i in ids}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h
M = {}
for a in ARMS:
    s0 = [bool(fb[a][i]['stable@0']) for i in ids]; s6 = [bool(fb[a][i]['stable@1e-06']) for i in ids]
    dn = [fill(parse(gen[a][i]['output'])) > GF[i] + .1 for i in ids]
    M[a] = dict(s0=sum(s0), s6=sum(s6), snd=sum(x and not d for x, d in zip(s0, dn)), dense=int(sum(dn)))
M['h2'] = dict(s0=round(.458 * N), s6=round(.550 * N), snd=round(.183 * N), dense=round(.58 * N))
json.dump(M, open(OUT + 'poster_numbers.json', 'w'), indent=1)
def save(fig, fn, q=80):
    p = OUT + fn[:-4] + '.png'; fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)
    im = Image.open(p).convert('RGB')
    if im.width > 1600: im = im.resize((1600, int(im.height * 1600 / im.width)), Image.LANCZOS)
    while True:
        im.save(OUT + fn, quality=q, optimize=True)
        if os.path.getsize(OUT + fn) <= 150_000 or q < 40: break
        q -= 8
    os.remove(p); print(fn, os.path.getsize(OUT + fn) // 1000, 'KB')
C0, C1, C2, GR = '#2b6cb0', '#90cdf4', '#2f855a', '#a0aec0'
# P1: Stable@1 bars with Wilson 95% CI: tol0, tol1e-6, stable-and-not-dense
order = ['sft', 'ep2', 'ep4', 'fvb', 'fill', 'h2', 'rft']
fig, ax = plt.subplots(figsize=(9, 4.2)); x = np.arange(len(order)); w = .26
for k, (key, lab, col) in enumerate([('s0', 'Stable@1 (tol 0)', C0), ('s6', 'Stable@1 (tol 1e-6)', C1), ('snd', 'stable AND not dense (tol 0)', C2)]):
    ps = [wilson(M[a][key], N) for a in order]
    ax.bar(x + (k - 1) * w, [p[0] for p in ps], w, color=col, label=lab, yerr=[[p[0] - p[1] for p in ps], [p[2] - p[0] for p in ps]], capsize=2.5, error_kw=dict(lw=.8, color='#333'))
    if key == 's0':
        for xi, p in zip(x, ps): ax.text(xi - w, p[0] + .09, f'{p[0]:.2f}', ha='center', fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([NAME[a] for a in order], fontsize=8.5)
ax.axvspan(2.5, 6.5, color='#f7fafc', zorder=-1); ax.text(4.5, .93, 'negative / exploratory arms (all start from ep2)', ha='center', fontsize=8, color='#555')
ax.set_ylim(0, 1); ax.set_ylabel('fraction of 131 dev captions'); ax.legend(fontsize=8, loc='upper left', frameon=False)
ax.set_title('Single-pass stability on dev131 (rollback off, 1 sample per caption; bars = 95% Wilson CI)', fontsize=10)
ax.spines[['top', 'right']].set_visible(False); save(fig, 'P1_stable_bars.jpg')
# P2: stability vs dense rate (the trade-off)
fig, ax = plt.subplots(figsize=(6.2, 4.6))
for a in order:
    xs, ys = M[a]['dense'] / N, M[a]['s0'] / N
    col = C2 if a in ('ep2', 'ep4') else ('#718096' if a == 'sft' else '#c05621')
    ax.scatter(xs, ys, s=70, color=col, zorder=3); OFF={'rft':(-8,8,'right'),'fvb':(6,8,'left'),'fill':(-6,-14,'right'),'ep4':(8,-12,'left')}.get(a,(6,4,'left')); ax.annotate(NAME[a]+(' (chair template collapse)' if a=='rft' else ''), (xs, ys), xytext=OFF[:2], textcoords='offset points', fontsize=8.5, ha=OFF[2])
ax.annotate('', xy=(M['ep4']['dense'] / N, M['ep4']['s0'] / N), xytext=(M['ep2']['dense'] / N, M['ep2']['s0'] / N), arrowprops=dict(arrowstyle='->', color=C2, lw=1.2))
ax.annotate('', xy=(M['ep2']['dense'] / N, M['ep2']['s0'] / N), xytext=(M['sft']['dense'] / N, M['sft']['s0'] / N), arrowprops=dict(arrowstyle='->', color=C2, lw=1.2))
ax.set_xlabel('dense rate (fill > GT fill + 0.1)'); ax.set_ylabel('Stable@1 (tol 0)'); ax.set_xlim(0, .7); ax.set_ylim(0, .75)
ax.set_title('Stability vs density on dev131: DPO add-ons buy stability by densifying', fontsize=10); ax.grid(alpha=.3); ax.spines[['top', 'right']].set_visible(False)
ax.text(.02, .70, 'green = prefix-DPO dose curve (SFT → ep2 → ep4)\norange = add-on arms from ep2', fontsize=7.5, color='#444', va='top')
save(fig, 'P2_stability_vs_density.jpg')
# P3: method pipeline diagram
fig, ax = plt.subplots(figsize=(11, 3.4)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.4); ax.axis('off')
boxes = [(0.1, 'Train captions\n(chairs, tables)', '#edf2f7'), (2.25, 'BrickGPT SFT samples\nbrick by brick\n(rejection sampling on)', '#ebf8ff'),
         (4.4, 'Gurobi stability check\n→ rollback event at\nfirst unstable brick', '#fffaf0'), (6.55, 'Prefix pair\nshared prefix P\nchosen: stable continuation\nrejected: rolled-back one', '#f0fff4'),
         (8.7, 'DPO (LoRA)\nβ=0.1, + NLL on chosen\nep2 = 2 epochs, ep4 = 4', '#faf5ff')]
for x0, t, c in boxes:
    ax.add_patch(FancyBboxPatch((x0, 1.25), 2.0, 1.6, boxstyle='round,pad=0.05', fc=c, ec='#4a5568', lw=1)); ax.text(x0 + 1.0, 2.05, t, ha='center', va='center', fontsize=8.6)
for x0 in [2.1, 4.25, 6.4, 8.55]: ax.annotate('', xy=(x0 + .15, 2.05), xytext=(x0, 2.05), arrowprops=dict(arrowstyle='->', lw=1.4))
ax.text(5.5, 0.75, 'Eval: one sample per dev caption, rollback OFF → Stable@1 (Gurobi tol 0 and 1e-6), CLIPScore, DSG fidelity, fill / dense rate', ha='center', fontsize=8.8,
        bbox=dict(boxstyle='round', fc='#fff5f5', ec='#c53030'))
ax.text(5.5, 3.2, 'Rollback-prefix DPO: turn BrickGPT\'s own inference-time rollbacks into preference pairs (no new labels, no RL)', ha='center', fontsize=10, weight='bold')
ax.text(5.5, 0.2, 'Pairs come from the model\'s own samples; prefix tokens cancel in DPO, so the gradient sits on the continuation after the shared prefix.', ha='center', fontsize=7.8, color='#555')
save(fig, 'P3_pipeline.jpg')
# P4: per-brick densification stats (GT, SFT, ep2, ep4, FVB, fill-bal, RFT)
def stats(a):
    out = dict(area=[], one=[], legs=[], fill=[])
    for i in ids:
        bs = parse(gt_txt(gen['ep2'][i])) if a == 'gt' else parse(gen[a][i]['output'])
        if not bs: continue
        out['area'].append(np.mean([h * w for h, w, *_ in bs])); out['one'].append(np.mean([h * w == 1 for h, w, *_ in bs])); out['fill'].append(fill(bs))
        if gen['ep2'][i]['category_id'] == '04379243':
            g = grid(bs); zt = int(np.argmax(g.sum((0, 1))))
            if zt >= 1:
                from scipy.ndimage import label as lab
                out['legs'].append(np.mean([lab(g[:, :, z])[1] for z in range(zt)]))
    return {k: float(np.mean(v)) for k, v in out.items()}
S = {a: stats(a) for a in ['gt'] + ARMS}
json.dump(S, open(OUT + 'perbrick_stats.json', 'w'), indent=1)
cols = ['gt', 'sft', 'ep2', 'ep4', 'fvb', 'fill', 'rft']; lbl = ['GT'] + [NAME[a] for a in cols[1:]]
fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, (k, t) in zip(axs, [('fill', 'fill (voxels / bbox)'), ('area', 'mean brick area (studs)'), ('one', '1x1 brick share'), ('legs', 'table leg components\n(per layer below top)')]):
    v = [S[a][k] for a in cols]; ax.bar(range(len(cols)), v, color=['#4a5568'] + ['#718096', C2, C2, '#c05621', '#c05621', '#c05621'])
    ax.axhline(S['gt'][k], color='#4a5568', lw=.8, ls='--'); ax.set_xticks(range(len(cols))); ax.set_xticklabels(lbl, rotation=45, ha='right', fontsize=7.5)
    ax.set_title(t, fontsize=9); ax.spines[['top', 'right']].set_visible(False)
    for j, y in enumerate(v): ax.text(j, y, f'{y:.2f}', ha='center', va='bottom', fontsize=6.8)
fig.suptitle('What "denser" means: same brick count, bigger bricks, fewer 1x1s, legs merge (dev131; dashed = GT)', fontsize=10, y=1.03)
save(fig, 'P4_perbrick.jpg')
print(json.dumps({a: {k: round(v, 3) for k, v in S[a].items()} for a in S}))
print({a: {k: round(v / N, 3) for k, v in M[a].items()} for a in M})
