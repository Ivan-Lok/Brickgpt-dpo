"""h2ep2 blob check (AI-generated, Claude, 2026-12-01). Read-only analysis of harvest2 ep2 samples vs GT.
Samples: S3 xfer/{east,west}/*-samples_*.jsonl (copied to DATA dir). Per-sample DSG scores were NOT found anywhere,
so groups are stable vs unstable (stable_strict) only."""
import json, glob, random, sys, re, statistics as st
import numpy as np
from PIL import Image, ImageDraw, ImageFont
DATA = sys.argv[1]; OUT = sys.argv[2]; V = "/mnt/project-files/brickgpt-project/views"
POOL = "/mnt/project-files/brickgpt-project/harvest2/pool_new_captions.jsonl"
rows = [json.loads(l) for f in sorted(glob.glob(DATA + "/*samples_*.jsonl")) for l in open(f)]
need = {r["prefix_id"] for r in rows}
gt = {}
for l in open(POOL):
    d = json.loads(l)
    if d["prefix_id"] in need: gt[d["prefix_id"]] = d
def parse(txt):
    b = []
    for l in txt.strip().splitlines():
        m = re.match(r"(\d+)x(\d+) \((-?\d+),(-?\d+),(-?\d+)\)", l.strip())
        if m: b.append(tuple(map(int, m.groups())))
    return b
def vox(b):
    x0 = min(t[2] for t in b); y0 = min(t[3] for t in b); z0 = min(t[4] for t in b)
    X = max(t[2] + t[0] for t in b) - x0; Y = max(t[3] + t[1] for t in b) - y0; Z = max(t[4] for t in b) - z0 + 1
    g = np.zeros((X, Y, Z), bool)
    for h, w, x, y, z in b: g[x - x0:x - x0 + h, y - y0:y - y0 + w, z - z0] = True
    return g
def metrics(b, g, ref=None):
    X, Y, Z = g.shape
    rep = [np.array_equal(g[:, :, z], g[:, :, z - 1]) for z in range(1, Z)]
    m = dict(n=len(b), height=Z, foot=X * Y, fill=g.sum() / g.size, rep_layers=float(np.mean(rep)) if rep else 0.0,
             frac_1x1=float(np.mean([t[0] == 1 and t[1] == 1 for t in b])))
    m["solid80"] = bool(m["fill"] >= 0.8)
    if ref is not None:
        a = np.zeros(tuple(max(p, q) for p, q in zip(g.shape, ref.shape)), bool); c = a.copy()
        a[:X, :Y, :Z] = g; c[:ref.shape[0], :ref.shape[1], :ref.shape[2]] = ref
        m["iou"] = float((a & c).sum() / (a | c).sum())
    return m
R = []
for r in rows:
    d = gt[r["prefix_id"]]; gb = parse(d["gt_bricks"]); gg = vox(gb); b = parse(r["continuation_txt"]); g = vox(b)
    m = metrics(b, g, gg); gm = metrics(gb, gg)
    m.update(sample_id=r["sample_id"], prefix_id=r["prefix_id"], caption=r["caption"], stop=r["stop_reason"], stable=bool(r["stable_strict"]),
             gt_n=gm["n"], gt_height=gm["height"], gt_foot=gm["foot"], gt_fill=gm["fill"], gt_rep=gm["rep_layers"], gt_1x1=gm["frac_1x1"],
             n_ratio=m["n"] / gm["n"], h_ratio=m["height"] / gm["height"], foot_ratio=m["foot"] / gm["foot"], fill_ratio=m["fill"] / gm["fill"],
             fill_gt10=bool(m["fill"] > gm["fill"] + 0.1), cat=d["category"])
    R.append(m)
json.dump(R, open(OUT + "/per_sample.json", "w"), indent=1, default=lambda o: o.item())
KEYS = ["n", "gt_n", "n_ratio", "height", "gt_height", "h_ratio", "foot_ratio", "fill", "gt_fill", "fill_ratio", "solid80", "fill_gt10", "rep_layers", "gt_rep", "frac_1x1", "gt_1x1", "iou"]
def summ(rs):
    o = {"count": len(rs)}
    for k in KEYS:
        v = [float(x[k]) for x in rs]
        o[k] = {"mean": round(float(np.mean(v)), 3), "median": round(float(np.median(v)), 3)} if v else None
    return o
eos = [r for r in R if r["stop"] == "eos"]; tr = [r for r in R if r["stop"] != "eos"]
S = {"all_eos": summ(eos), "eos_stable": summ([r for r in eos if r["stable"]]), "eos_unstable": summ([r for r in eos if not r["stable"]]),
     "truncated(height/cap)": summ(tr), "truncated_stable": summ([r for r in tr if r["stable"]])}
# GT reference: unique GTs among the eos samples' prefixes
seen = {}
for r in R: seen[r["prefix_id"]] = r
gtr = [dict(n=x["gt_n"], gt_n=x["gt_n"], n_ratio=1, height=x["gt_height"], gt_height=x["gt_height"], h_ratio=1, foot_ratio=1, fill=x["gt_fill"], gt_fill=x["gt_fill"],
            fill_ratio=1, solid80=x["gt_fill"] >= .8, fill_gt10=False, rep_layers=x["gt_rep"], gt_rep=x["gt_rep"], frac_1x1=x["gt_1x1"], gt_1x1=x["gt_1x1"]) for x in seen.values()]
S["GT_ref(71 prefixes)"] = {"count": len(gtr), **{k: {"mean": round(float(np.mean([float(x[k]) for x in gtr])), 3), "median": round(float(np.median([float(x[k]) for x in gtr])), 3)} for k in KEYS if k != "iou"}}
# stable & fill-based blob subgroups
S["eos_stable_&_solid80"] = summ([r for r in eos if r["stable"] and r["solid80"]])
S["eos_stable_&_fill>gt+0.1"] = summ([r for r in eos if r["stable"] and r["fill_gt10"]])
# paired
byp = {}
for r in eos: byp.setdefault(r["prefix_id"], []).append(r)
pairs = [(next(x for x in v if x["stable"]), next(x for x in v if not x["stable"])) for v in byp.values() if len(v) == 2 and sum(x["stable"] for x in v) == 1]
S["paired_stable_minus_unstable"] = {"n_captions": len(pairs), **{k: round(float(np.mean([a[k] - b[k] for a, b in pairs])), 3) for k in ["n", "n_ratio", "height", "fill", "rep_layers", "frac_1x1", "iou"]}}
S["both_stable_captions"] = sum(1 for v in byp.values() if len(v) == 2 and all(x["stable"] for x in v)); S["both_unstable_captions"] = sum(1 for v in byp.values() if len(v) == 2 and not any(x["stable"] for x in v))
S["by_category_eos_stable"] = {c: summ([r for r in eos if r["stable"] and r["cat"] == c])["fill"] | {"count": sum(1 for r in eos if r["stable"] and r["cat"] == c)} for c in sorted({r["cat"] for r in R})}
json.dump(S, open(OUT + "/stats.json", "w"), indent=1)
# contact sheets
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
def tile(r, gtt=False):
    p = f"{V}/{'h2gt_b1' if gtt else 'h2ep2_b1'}/{r['sample_id']}_grid.png"
    im = Image.open(p).convert("RGB").resize((400, 400)); T = Image.new("RGB", (400, 62), "white"); d = ImageDraw.Draw(T)
    if gtt: lab = [f"GT  n={r['gt_n']} h={r['gt_height']} fill={r['gt_fill']:.2f}", ""]
    else: lab = [r["caption"][:60], f"stable={'Y' if r['stable'] else 'N'} DSG=n/a fill={r['fill']:.2f} n/gt_n={r['n']}/{r['gt_n']}"]
    d.text((4, 2), lab[0], fill="black", font=FONT); d.text((4, 24), lab[1], fill="black", font=FONT)
    C = Image.new("RGB", (400, 462), "white"); C.paste(im, (0, 0)); C.paste(T, (0, 400)); return C
def sheet(items, name, with_gt):
    tiles = []
    for r in items:
        tiles.append(tile(r)); 
        if with_gt: tiles.append(tile(r, True))
    rowsn = (len(tiles) + 3) // 4; S_ = Image.new("RGB", (1600, 462 * rowsn), "white")
    for i, t in enumerate(tiles): S_.paste(t, ((i % 4) * 400, (i // 4) * 462))
    S_.save(f"{OUT}/{name}.png", optimize=True)
rnd = random.Random(0)
def pick(c): c = sorted(c, key=lambda r: r["sample_id"]); return rnd.sample(c, min(8, len(c)))
import os
have = lambda r: os.path.exists(f"{V}/h2ep2_b1/{r['sample_id']}_grid.png")
E_ = [r for r in eos if have(r)]
sheet(pick([r for r in E_ if r["stable"]]), "sheet1_stable_eos_random8_with_GT", True)
sheet(pick([r for r in E_ if r["stable"] and (r["solid80"] or r["fill_gt10"])]), "sheet2_stable_eos_solid_or_fill_gt10_random8_with_GT", True)
sheet(pick([r for r in E_ if not r["stable"]]), "sheet3_unstable_eos_random8_with_GT", True)
print(json.dumps(S, indent=1))
