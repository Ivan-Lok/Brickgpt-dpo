"""Sheets of DeepSeek solid=Y/? samples for Opus R/X grading (AI-generated, Claude, 2026-12-01).
usage: python solid_sheets.py <solid.jsonl> <samples_merged> <renders> <gt renders> <pool> <out dir> [skip_done.json]"""
import io, json, os, sys, textwrap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bon_judge as bj
from PIL import Image, ImageDraw, ImageFont
sf, smf, R, G, pf, od = sys.argv[1:7]
skip = set(json.load(open(sys.argv[7]))) if len(sys.argv) > 7 and os.path.exists(sys.argv[7]) else set()
pool = {json.loads(l)["prefix_id"]: json.loads(l) for l in open(pf)}
S = {json.loads(l)["sample_id"]: json.loads(l) for l in open(smf)}
X = [json.loads(l) for l in open(sf)]
X = [x for x in X if x["solid"] != "N" and x["sample_id"] not in skip]
os.makedirs(od, exist_ok=True)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13); T = 256; idx = []
start = len(json.load(open(f"{od}/index.json"))) if os.path.exists(f"{od}/index.json") else 0
for i in range(0, len(X), 4):
    ch = X[i:i + 4]; sh = Image.new("RGB", (2 * T + 360, len(ch) * (T + 30)), "white"); d = ImageDraw.Draw(sh)
    for r, x in enumerate(ch):
        s = S[x["sample_id"]]; p = pool[s["prefix_id"]]; num = start + i + r + 1; y0 = r * (T + 30)
        g = f"{G}/{s['uid']}.png"
        gi = Image.open(g).convert("RGB").resize((T, T)) if os.path.exists(g) else Image.open(io.BytesIO(bj.voxel_png(p["gt_bricks"]))).resize((T, T))
        im, _ = bj.img_bytes(x["sample_id"], R, p["prefix_txt"] + s["continuation_txt"])
        sh.paste(gi, (0, y0 + 24)); sh.paste(Image.open(io.BytesIO(im)).convert("RGB").resize((T, T)), (T + 20, y0 + 24))
        d.text((4, y0 + 4), f"#{num}  GT | sample", fill="red", font=font)
        d.multiline_text((2 * T + 30, y0 + 24), "\n".join(textwrap.wrap("Caption: " + s["caption"], 46) + [""] + textwrap.wrap("DeepSeek solid: " + x["raw"], 46))[:800], fill="black", font=font)
        idx.append(dict(num=num, sample_id=x["sample_id"]))
    sh.save(f"{od}/solid_{(start + i) // 4:02d}.png")
old = json.load(open(f"{od}/index.json")) if os.path.exists(f"{od}/index.json") else []
json.dump(old + idx, open(f"{od}/index.json", "w"), indent=1); print(len(idx), "samples ->", od)
