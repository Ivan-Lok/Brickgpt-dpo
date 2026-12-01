# Team-update gallery: voxel renders of dev131 builds for SFT / ep2 / ep4 / FVB / fill-bal / RFT-nd v3_hi vs GT.
# AI-generated (Claude, team-update thread, 2026-12-01). Inputs: S3 generated_dataset.json + failures.json per arm, DSG jsonl.
import json, re, random, textwrap, sys, os
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
D = '/tmp/claude-0/gal/dl/'; R = '/mnt/project-files/brickgpt-project/dsg/results/'; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
PAT = re.compile(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)")
parse = lambda t: [tuple(map(int, m.groups())) for m in PAT.finditer(t or "")]
ARMS = ['sft', 'ep2', 'ep4', 'fvb', 'fill', 'rft']
NAME = {'gt': 'GT', 'sft': 'SFT', 'ep2': 'DPO ep2', 'ep4': 'DPO ep4', 'fvb': 'FVB', 'fill': 'FVB fill-bal', 'rft': 'RFT-nd v3_hi'}
gen = {a: {x['object_id']: x for x in json.load(open(D + f'{a}_gen.json'))} for a in ARMS}
fb = {a: {b['object_id']: b for b in json.load(open(D + f'{a}_failures.json'))['builds']} for a in ARMS}
ids = sorted(gen['ep2'])
CAP = {i: gen['ep2'][i]['caption'] for i in ids}
CAT = {i: ('chair' if gen['ep2'][i]['category_id'] == '03001627' else 'table') for i in ids}
def gt_txt(e):
    m = e['messages']; return next((x['content'] for x in reversed(m) if x['role'] == 'assistant'), '')
B = {'gt': {i: parse(gt_txt(gen['ep2'][i])) for i in ids}}
for a in ARMS: B[a] = {i: parse(gen[a][i]['output']) for i in ids}
def dsg(f, arm):
    p = R + f
    if not os.path.exists(p): return {}
    return {j['object_id']: j['score'] for j in map(json.loads, open(p)) if j['arm'] == arm and j.get('seed', 0) == 0 and 'score' in j}
DS = {'gt': dsg('full_both_s0.jsonl', 'gt'), 'sft': dsg('full_both_s0.jsonl', 'sft'), 'ep2': dsg('full_both_s0.jsonl', 'prefix'),
      'ep4': dsg('full_both_s0.jsonl', 'prefix_ep4'), 'fvb': dsg('fvb_it1_e2_both_s0.jsonl', 'fvb_it1_e2'),
      'fill': dsg('fvb_fill_s24_both_s0.jsonl', 'fvb_fill_s24'), 'rft': {}}
for a, v in DS.items(): print('DSG', a, len(v))
def grid(bs):
    Z = max(b[4] for b in bs) + 1; g = np.zeros((20, 20, Z), bool)
    for h, w, x, y, z in bs: g[x:x + h, y:y + w, z] = True
    return g
def feats(bs):
    if not bs: return None
    g = grid(bs); Z = g.shape[2]; xs, ys, zs = np.where(g)
    vol = (np.ptp(xs) + 1) * (np.ptp(ys) + 1) * (np.ptp(zs) + 1)
    L = [frozenset((h, w, x, y) for h, w, x, y, z in bs if z == k) for k in range(Z)]
    rep = float(np.mean([L[z] == L[z - 2] for z in range(2, Z)])) if Z > 2 else 0.0
    area = g.sum((0, 1)); zt = int(np.argmax(area))
    # leg components: 4-connected components of the union footprint of layers below the widest layer
    legs = None
    if zt >= 1:
        cs = []
        for z in range(zt):
            fp = g[:, :, z]; seen = np.zeros_like(fp); c = 0
            for x0, y0 in zip(*np.where(fp)):
                if seen[x0, y0]: continue
                c += 1; stk = [(x0, y0)]; seen[x0, y0] = True
                while stk:
                    x, y = stk.pop()
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        u, v = x + dx, y + dy
                        if 0 <= u < 20 and 0 <= v < 20 and fp[u, v] and not seen[u, v]: seen[u, v] = True; stk.append((u, v))
            cs.append(c)
        legs = float(np.mean(cs))
    return dict(n=len(bs), h=Z, fill=float(g.sum() / vol), rep=rep, legs=legs, area=float(np.mean([h * w for h, w, *_ in bs])))
F = {a: {i: feats(B[a][i]) for i in ids} for a in ['gt'] + ARMS}
def st(a, i):
    b = fb[a][i]; return bool(b['stable@0']), bool(b['stable@1e-06']), int(b.get('floating_bricks') or 0)
def dense(a, i): return F[a][i]['fill'] > F['gt'][i]['fill'] + .1
def draw(ax, bs, title, col):
    ax.set_axis_off(); ax.set_title(title, fontsize=7.6, color=col, pad=0, linespacing=1.15)
    if not bs: return
    Z = max(b[4] for b in bs) + 1; S = max(20, Z)
    vox = np.zeros((20, 20, S), bool); fc = np.empty((20, 20, S), object); cm = plt.get_cmap('viridis')
    for (h, w, x, y, z) in bs:
        x2, y2 = min(x + h, 20), min(y + w, 20); vox[x:x2, y:y2, z] = True
        fc[x:x2, y:y2, z] = matplotlib.colors.to_hex(cm(0.15 + 0.8 * z / max(S - 1, 1)))
    ax.voxels(vox, facecolors=fc, edgecolor='#333', linewidth=0.08)
    ax.set_box_aspect((1, 1, S / 20)); ax.view_init(24, -55)
def label(a, i):
    f = F[a][i]; d = DS[a].get(i)
    if a == 'gt':
        return f"GT  {f['n']} bricks, h {f['h']}\nfill {f['fill']:.2f}" + (f"  legs {f['legs']:.1f}" if CAT[i] == 'table' and f['legs'] else ''), '#222'
    s0, s6, fl = st(a, i)
    s = 'STABLE' if s0 else ('stable@1e-6 only' if s6 else (f'UNSTABLE ({fl} floating)' if fl else 'UNSTABLE (collapse)'))
    col = '#1a7f37' if s0 else ('#b58100' if s6 else '#c62828')
    l2 = f"{f['n']} bricks, h {f['h']}, fill {f['fill']:.2f}" + (' DENSE' if dense(a, i) else '')
    l3 = []
    if CAT[i] == 'table' and f['legs'] is not None: l3.append(f"legs {f['legs']:.1f}")
    if f['rep'] > .5: l3.append(f"rep-layers {f['rep']:.2f}")
    if d is not None: l3.append(f"DSG {d:.2f}")
    return f"{NAME[a]}: {s}\n{l2}\n{'  '.join(l3)}", col
def save(fig, fn, q=72, maxw=1500):
    p = OUT + fn.replace('.jpg', '.png'); fig.savefig(p, dpi=100); plt.close(fig)
    im = Image.open(p).convert('RGB')
    if im.width > maxw: im = im.resize((maxw, int(im.height * maxw / im.width)), Image.LANCZOS)
    while True:
        im.save(OUT + fn, quality=q, optimize=True)
        if os.path.getsize(OUT + fn) <= 150_000 or q <= 35: break
        q -= 7
    os.remove(p); print(fn, os.path.getsize(OUT + fn) // 1000, 'KB q', q)
def cmp_sheet(sel, fn, title, cols):
    n = len(sel); w = max(8.4, 1.75 * len(cols)); capn = 150 if len(cols) > 4 else 105
    fig = plt.figure(figsize=(w, 2.35 * n + 0.8))
    sf = fig.subfigures(n + 1, 1, height_ratios=[0.8] + [2.35] * n)
    sf[0].text(0.5, 0.45, title, ha='center', fontsize=10, weight='bold')
    sf[0].text(0.5, 0.02, 'green = stable (Gurobi tol 0), amber = stable only at 1e-6, red = unstable; colour = height; DENSE = fill > GT fill + 0.1', ha='center', fontsize=7.5, color='#555')
    for r, (i, note) in enumerate(sel):
        s = sf[r + 1]; s.suptitle((f'{note}  ' if note else '') + f'[{CAT[i]}] ' + textwrap.shorten(CAP[i], capn), fontsize=8.3, weight='bold', x=0.01, ha='left', y=0.995)
        for c, a in enumerate(cols):
            ax = s.add_subplot(1, len(cols), c + 1, projection='3d'); t, col = label(a, i); draw(ax, B[a][i], t, col)
        s.subplots_adjust(left=0, right=1, top=0.70, bottom=0, wspace=0)
    save(fig, fn)
rng = random.Random(0); IDX = {}
def pick(cands, k, used):
    c = [i for i in cands if i not in used]; rng.shuffle(c); return c[:k]
# 1. same caption across all models: 5 captions (2 chairs, 3 tables), stratified so ep2 stable in some, unstable in others
used = set()
ch = [i for i in ids if CAT[i] == 'chair']; tb = [i for i in ids if CAT[i] == 'table']
sel = pick([i for i in ch if st('ep2', i)[0]], 1, used) + pick([i for i in ch if not st('ep2', i)[0]], 1, used)
used |= set(sel)
sel += pick([i for i in tb if st('ep2', i)[0] and not dense('ep2', i)], 2, used); used |= set(sel)
sel += pick([i for i in tb if not st('ep2', i)[0]], 1, used); used |= set(sel)
IDX['G0_all_models'] = sel
cmp_sheet([(i, '') for i in sel[:3]], 'G0a_all_models.jpg', 'Same caption, every model (random dev131 captions, part 1)', ['gt'] + ARMS)
cmp_sheet([(i, '') for i in sel[3:]], 'G0b_all_models.jpg', 'Same caption, every model (random dev131 captions, part 2)', ['gt'] + ARMS)
# 2. per-model sheets: 2 good, 2 typical (random), 2 model-specific failure; shown next to GT and ep2 (SFT for the ep2 sheet)
def good(a): return sorted([i for i in ids if st(a, i)[0] and not dense(a, i) and 0.75 <= F[a][i]['n'] / F['gt'][i]['n'] <= 1.3],
                           key=lambda i: -(DS[a].get(i, 0.8)))[:12]
FAIL = {
 'sft': ('floating bricks', lambda i: not st('sft', i)[0] and st('sft', i)[2] > 0, lambda i: -st('sft', i)[2]),
 'ep2': ('floating bricks', lambda i: not st('ep2', i)[0] and st('ep2', i)[2] > 0, lambda i: -st('ep2', i)[2]),
 'ep4': ('densified / runaway', lambda i: dense('ep4', i) or F['ep4'][i]['n'] > 1.5 * F['gt'][i]['n'], lambda i: -(F['ep4'][i]['n'] / F['gt'][i]['n'])),
 'fvb': ('densified', lambda i: dense('fvb', i) and not dense('ep2', i), lambda i: -(F['fvb'][i]['fill'] - F['gt'][i]['fill'])),
 'fill': ('merged legs / dense', lambda i: CAT[i] == 'table' and F['fill'][i]['legs'] is not None and F['gt'][i]['legs'] is not None and F['fill'][i]['legs'] <= F['gt'][i]['legs'] - 1 and dense('fill', i), lambda i: F['fill'][i]['legs'] - F['gt'][i]['legs']),
 'rft': ('repeated layers / tall', lambda i: F['rft'][i]['rep'] > .6 and F['rft'][i]['h'] > F['gt'][i]['h'], lambda i: -F['rft'][i]['rep']),
}
TITLE = {'sft': 'BrickGPT SFT (baseline, Stable@1 .137)', 'ep2': 'Prefix-DPO ep2 (Stable@1 .443)', 'ep4': 'Prefix-DPO ep4 (Stable@1 .618)',
         'fvb': 'FVB first-violation DPO (Stable@1 .603, 58% dense)', 'fill': 'FVB fill-balanced (Stable@1 .595, 52% dense)',
         'rft': 'RFT-nd v3_hi (Stable@1 .595, 24% dense, repeated layers .56)'}
REF = {'sft': 'ep2', 'ep2': 'sft', 'ep4': 'ep2', 'fvb': 'ep2', 'fill': 'ep2', 'rft': 'ep2'}
for k, a in enumerate(ARMS):
    u = set(); g = pick(good(a), 2, u); u |= set(g)
    t = pick(ids, 2, u); u |= set(t)
    nm, cond, key = FAIL[a]; fl = [i for i in sorted([i for i in ids if cond(i)], key=key) if i not in u][:2]
    rows = [(i, 'GOOD') for i in g] + [(i, 'RANDOM') for i in t] + [(i, 'FAIL: ' + nm) for i in fl]
    IDX[f'G{k+1}_{a}'] = rows
    cmp_sheet(rows, f'G{k+1}_{a}.jpg', f'{TITLE[a]}\n2 good, 2 random, 2 typical failures (left: GT, middle: {NAME[REF[a]]}, right: {NAME[a]})', ['gt', REF[a], a])
json.dump({k: [(r if isinstance(r, str) else r[0]) for r in v] for k, v in IDX.items()}, open(OUT + 'gallery_index.json', 'w'), indent=1)
# summary stats for the doc
for a in ['gt'] + ARMS:
    v = [F[a][i] for i in ids]; tl = [F[a][i]['legs'] for i in ids if CAT[i] == 'table' and F[a][i]['legs'] is not None]
    print(a, 'fill %.3f rep %.3f h %.1f area %.2f table_legs %.2f' % (np.mean([x['fill'] for x in v]), np.mean([x['rep'] for x in v]), np.median([x['h'] for x in v]), np.mean([x['area'] for x in v]), np.mean(tl)))
