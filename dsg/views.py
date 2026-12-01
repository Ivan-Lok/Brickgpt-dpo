"""LDR -> voxel grid -> 4 matplotlib views (AI-generated, Claude, 2026-12-01)."""
import sys, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
DIM = {"3005": (1, 1), "3004": (2, 1), "3010": (4, 1), "3009": (6, 1), "3008": (8, 1), "3003": (2, 2), "3001": (4, 2), "2456": (6, 2)}
def parse(path):
    bricks = []
    for l in open(path):
        p = l.split()
        if len(p) < 15 or p[0] != "1": continue
        x, y, z = map(float, p[2:5]); R = np.array(list(map(float, p[5:14]))).reshape(3, 3)
        sx, sz = DIM[p[14].upper().replace(".DAT", "")]
        ext = np.abs(R) @ np.array([sx * 20, 24, sz * 20])
        x0 = int(round((x - ext[0] / 2) / 20)); z0 = int(round((z - ext[2] / 2) / 20))
        bricks.append((x0, z0, int(round(ext[0] / 20)), int(round(ext[2] / 20)), int(round(-y / 24))))
    return bricks
def grid(bricks):
    xs = [b[0] for b in bricks]; zs = [b[1] for b in bricks]; ys = [b[4] for b in bricks]
    mx, mz, my = min(xs), min(zs), min(ys)
    X = max(b[0] + b[2] for b in bricks) - mx; Z = max(b[1] + b[3] for b in bricks) - mz; Y = max(ys) - my + 1
    g = np.zeros((X, Z, Y), bool)
    for x0, z0, w, d, y in bricks: g[x0 - mx:x0 - mx + w, z0 - mz:z0 - mz + d, y - my] = True
    return g
VIEWS = [("front-left", 25, -55), ("front-right", 25, 35), ("back", 25, 145), ("top", 80, -90)]
def render(g, elev, azim, size=256):
    fig = plt.figure(figsize=(3.2, 3.2), dpi=size / 3.2); ax = fig.add_subplot(projection="3d")
    ax.voxels(g, facecolors="#c9b45a", edgecolor="#555", linewidth=0.15); S = max(g.shape)
    ax.set_xlim(0, S); ax.set_ylim(0, S); ax.set_zlim(0, S); ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev, azim); ax.set_axis_off(); fig.subplots_adjust(0, 0, 1, 1)
    fig.canvas.draw(); im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    plt.close(fig); return im
def make(ldr, outdir):
    oid = os.path.basename(ldr)[:-4]
    if os.path.exists(f"{outdir}/{oid}_grid.png"): return
    g = grid(parse(ldr)); ims = [render(g, e, a) for _, e, a in VIEWS]
    for (n, _, _), im in zip(VIEWS, ims): im.save(f"{outdir}/{oid}_{n}.png")
    G = Image.new("RGB", (512, 512), "white")
    for k, im in enumerate(ims): G.paste(im.resize((256, 256)), ((k % 2) * 256, (k // 2) * 256))
    G.save(f"{outdir}/{oid}_grid.png")
if __name__ == "__main__":
    from multiprocessing import Pool
    src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
    fs = [os.path.join(src, f) for f in sorted(os.listdir(src)) if f.endswith(".ldr")]
    if len(sys.argv) > 3: fs = [f for f in fs if os.path.basename(f)[:-4] in set(open(sys.argv[3]).read().split())]
    with Pool(4) as p: p.starmap(make, [(f, dst) for f in fs])
