"""Sample-level conflict check (AI-generated, Claude, 2026-12-01; Ivan 21:35 ET): DeepSeek level vs numbers.
Flags samples used in level pairs where F has DINO-vs-GT in the bottom 20% or fill > GT fill + .15,
or X has DINO-vs-GT or IoU in the top 30%. Writes flagged.jsonl + contact sheets (GT | sample | caption, level hidden).
usage: python bon_conflict.py <pairs dir> <levels.jsonl> <scores.jsonl> <renders dir> <gt renders> <pool> <out dir>"""
import io, json, os, random, sys, textwrap
import numpy as np
pd, lvf, scf, R, G, poolf, od = sys.argv[1:8]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bon_judge as bj
from PIL import Image, ImageDraw, ImageFont
lv = {json.loads(l)["sample_id"]: json.loads(l) for l in open(lvf)}
sc = {json.loads(l)["sample_id"]: json.loads(l) for l in open(scf)}
pool = {json.loads(l)["prefix_id"]: json.loads(l) for l in open(poolf)}
pairs = [json.loads(l) for f in ("train_mix.jsonl", "heldout_guard.jsonl") for l in open(f"{pd}/{f}")]
used = {p["chosen_sample"] for p in pairs} | {p["rejected_sample"] for p in pairs if p["pair_kind"] == "G"}
st = [s for s in sc.values() if s["stable_strict"] and s.get("dino_vs_gt") is not None]
d20, d70 = np.percentile([s["dino_vs_gt"] for s in st], [20, 70])
i70 = np.percentile([s["iou"] for s in st], 70)
flag = []
for sid in used:
    l, s = lv.get(sid, {}).get("level"), sc.get(sid, {})
    d, why = s.get("dino_vs_gt"), []
    if l == "F":
        if d is not None and d < d20: why.append(f"F but DINO {d:.3f} < p20 {d20:.3f}")
        if s.get("fill", 0) > s["gt"]["fill"] + .15: why.append(f"F but fill {s['fill']:.2f} vs GT {s['gt']['fill']:.2f}")
    if l == "X":
        if d is not None and d > d70: why.append(f"X but DINO {d:.3f} > p70")
        if s.get("iou", 0) > i70: why.append(f"X but IoU {s['iou']:.3f} > p70")
    if why: flag.append(dict(sample_id=sid, uid=s["uid"], prefix_id=s["prefix_id"], deepseek_level=l, deepseek_raw=lv[sid]["raw"], why=why))
os.makedirs(od, exist_ok=True)
random.seed(0); random.shuffle(flag)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
S = {}
T = 256
for i in range(0, len(flag), 4):
    ch = flag[i:i + 4]; sh = Image.new("RGB", (2 * T + 360, len(ch) * (T + 30)), "white"); dr = ImageDraw.Draw(sh)
    for r, x in enumerate(ch):
        x["num"] = i + r + 1; y0 = r * (T + 30); p = pool[x["prefix_id"]]
        g = f"{G}/{x['uid']}.png"
        gi = Image.open(g).convert("RGB").resize((T, T)) if os.path.exists(g) else Image.open(io.BytesIO(bj.voxel_png(p["gt_bricks"]))).resize((T, T))
        si = f"{R}/{x['sample_id']}.png"
        im = Image.open(si).convert("RGB").resize((T, T)) if os.path.exists(si) else None
        sh.paste(gi, (0, y0 + 24))
        if im: sh.paste(im, (T + 20, y0 + 24))
        dr.text((4, y0 + 4), f"#{x['num']}  GT | sample", fill="red", font=font)
        dr.multiline_text((2 * T + 30, y0 + 24), "\n".join(textwrap.wrap("Caption: " + p["caption"], 46))[:700], fill="black", font=font)
    sh.save(f"{od}/conflict_{i // 4:02d}.png")
with open(f"{od}/flagged.jsonl", "w") as f:
    for x in flag: f.write(json.dumps(x) + "\n")
print(len(used), "samples in pairs;", len(flag), "flagged;", f"dino p20 {d20:.3f} p70 {d70:.3f}")
