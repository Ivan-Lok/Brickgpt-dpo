"""brick-text per_sample.jsonl -> same 4 voxel views as views.py (AI-generated, Claude, 2026-12-01)."""
import sys, os, json, re
from multiprocessing import Pool
from PIL import Image
from views import grid, render, VIEWS
pat = re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
def make(oid, txt, dst):
    if os.path.exists(f"{dst}/{oid}_grid.png"): return
    bs = [(X, Y, h, w, Z) for h, w, X, Y, Z in (tuple(map(int, m.groups())) for m in pat.finditer(txt))]
    G = Image.new("RGB", (512, 512), "white")
    if bs:
        g = grid(bs); ims = [render(g, e, a) for _, e, a in VIEWS]
        for (n, _, _), im in zip(VIEWS, ims): im.save(f"{dst}/{oid}_{n}.png")
        for k, im in enumerate(ims): G.paste(im.resize((256, 256)), ((k % 2) * 256, (k // 2) * 256))
    G.save(f"{dst}/{oid}_grid.png")
if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
    rows = [json.loads(l) for l in open(src)]
    with Pool(4) as p: p.starmap(make, [(r["object_id"], r["output"], dst) for r in rows])
