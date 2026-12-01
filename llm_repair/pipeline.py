"""LLM-guided repair of GG'd rollback pairs (AI-generated, 2026-11-30; declare in AI_USE_LOG.md). CPU only.

The LLM (DeepSeek, OpenAI-compatible API) sees: caption, GT (loose size reference + per-layer ASCII), the model's stable
prefix (per-layer ASCII), and the model's GG'd continuation. It returns a per-layer RECTANGLE plan for the rest of the
build. Code (not the LLM) turns the plan into bricks: large staggered bricks, searched so no part floats, then the
hole-fill rule. Gurobi stability is checked on the EC2 box afterwards (gurobi_check.py via tools/boxctl.sh).

Usage (needs env DEEPSEEK_API_KEY; api.deepseek.com must be in the environment's allowed hosts):
  python3 pipeline.py --ids 45 129 144 166 244 --out runs/pilot1          # or --n 10 --seed 0
  python3 pipeline.py --ids 45 --dry                                     # print the prompt only, no API call
Outputs in --out: <id>.json per case (prompt, raw responses, plan, repair_txt, checks) + summary.json.
"""
import argparse, json, os, random, re, sys, time, urllib.request
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from brickrl.connectivity_guard import components  # noqa: E402

PAT = re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
P = lambda t: [tuple(map(int, m.groups())) for m in PAT.finditer(t)]
TXT = lambda bs: ''.join(f"{h}x{w} ({x},{y},{z})\n" for h, w, x, y, z in bs)
DIMS = [(2, 6), (6, 2), (2, 4), (4, 2), (1, 8), (8, 1), (1, 6), (6, 1), (2, 2), (1, 4), (4, 1), (1, 2), (2, 1), (1, 1)]
W = 20
KEEP = re.compile(r'slat|open|gap|hole|grid|lattice|frame|ladder|spindle|rung|cut-?out|hollow|perforat|woven|mesh', re.I)

SYSTEM = """You repair LEGO builds on a 20x20 grid (x = row 0..19, y = column 0..19, z = layer, built bottom-up).
A brick at layer z is connected only to bricks it overlaps at layer z-1 or z+1 (no sideways connection). Everything must
connect down to z=0. Rules for a good repair:
1. Keep the model's existing prefix exactly; continue from it (you may also fill free cells of its top layer).
2. Every new cell must sit on a cell of the layer below, OR be part of the same rectangle as cells that do (short
   overhangs are fine, long unsupported spans are not).
3. Tabletops and seats: one solid flat layer (or two), no holes, unless the caption says slatted/open/glass.
4. Backrests: solid flat panel; fill holes in the middle unless the caption says slatted/open.
5. Legs and thin details already in the prefix stay as they are.
6. Match the caption. Use the GT only as a loose reference for overall height and footprint; do NOT copy it cell by cell.
7. Do not build higher than about the GT height + 2 layers.
Answer ONLY with JSON: {"why": "<one sentence>", "layers": [{"z": <int>, "rects": [[x0, x1, y0, y1], ...]}, ...]}
Rects are inclusive cell ranges. List layers from the prefix's top layer upward, in order. The rects of a layer are the
cells that layer should cover in total (existing cells included)."""


def grid_str(bs, z, x0=0, x1=W - 1, y0=0, y1=W - 1):
    g = [['.'] * (y1 - y0 + 1) for _ in range(x1 - x0 + 1)]
    for h, w, x, y, zz in bs:
        if zz != z:
            continue
        for i in range(h):
            for j in range(w):
                if x0 <= x + i <= x1 and y0 <= y + j <= y1:
                    g[x + i - x0][y + j - y0] = '#'
    return '\n'.join(f"x{x0 + k:02d} " + ''.join(r) for k, r in enumerate(g))


def describe(bs, label, last_n=None):
    if not bs:
        return f"{label}: empty\n"
    Z = max(b[4] for b in bs) + 1
    zs = range(Z) if last_n is None else range(max(0, Z - last_n), Z)
    out = [f"{label}: {len(bs)} bricks, layers 0..{Z - 1}. y columns 0..19 left to right."]
    if last_n is not None and Z > last_n:
        for z in range(0, Z - last_n):
            cells = [(x + i, y + j) for h, w, x, y, zz in bs if zz == z for i in range(h) for j in range(w)]
            xs, ys = zip(*cells)
            out.append(f"  z={z}: {len(cells)} cells, bbox x{min(xs)}-{max(xs)} y{min(ys)}-{max(ys)}")
    for z in zs:
        out.append(f"z={z}:\n" + grid_str(bs, z))
    return '\n'.join(out) + '\n'


def build_prompt(r, gt):
    pb, rj = P(r['prefix_txt']), P(r['rejected_txt'])
    full_rj = pb + rj
    fl = [full_rj[i] for c in components(full_rj) if not c['grounded'] for i in c['idx']]
    flz = sorted({b[4] for b in fl})
    gz = max(b[4] for b in gt) + 1
    return (f"Caption: {r['caption']}\n\nGT reference (loose): {len(gt)} bricks, height {gz} layers.\n"
            + describe(gt, 'GT') + "\n" + describe(pb, "MODEL PREFIX (keep exactly)")
            + f"\nThe model's own continuation added {len(rj)} bricks and FAILED: floating bricks at layers {flz}. "
              f"Its layers above the prefix were:\n"
            + '\n'.join(f"z={z}:\n" + grid_str(full_rj, z) for z in sorted({b[4] for b in rj}))
            + "\n\nWrite the repaired continuation as a rectangle plan (JSON only).")


def call_llm(messages, model, temperature):
    key = os.environ["DEEPSEEK_API_KEY"]
    body = json.dumps(dict(model=model, messages=messages, temperature=temperature,
                           response_format={"type": "json_object"}, max_tokens=4000)).encode()
    req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    for a in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as f:
                d = json.load(f)
            return d["choices"][0]["message"]["content"], d.get("usage", {})
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 ** a * 3)
    raise RuntimeError(f"API failed: {err}")


def occ(bs, z):
    return {(x + i, y + j) for h, w, x, y, zz in bs if zz == z for i in range(h) for j in range(w)}


def fl_count(bs):
    return sum(len(c['idx']) for c in components(bs) if not c['grounded'])


def tile_layer(cells, z, base, rng):
    """Cover `cells` at layer z with large bricks; search orders so the build (base + bricks) floats least."""
    def greedy(order, dims):
        rem, out = set(cells), []
        for (x, y) in order:
            if (x, y) not in rem:
                continue
            for h, w in dims:
                cc = {(x + i, y + j) for i in range(h) for j in range(w)}
                if cc <= rem:
                    out.append((h, w, x, y, z)); rem -= cc; break
        return out
    best = None
    base_dims = sorted(DIMS, key=lambda d: -d[0] * d[1])
    tries = [(sorted(cells), base_dims), (sorted(cells, key=lambda c: (c[1], c[0])), base_dims),
             (sorted(cells, reverse=True), base_dims), (sorted(cells, key=lambda c: (c[1], c[0]), reverse=True), base_dims)]
    for s in range(60):
        o = list(cells); rng.shuffle(o)
        tries.append((o, sorted(DIMS, key=lambda d: -d[0] * d[1] + rng.random() * 2.5)))
    for order, dims in tries:
        t = greedy(order, dims)
        key = (fl_count(base + t), sum(h * w <= 2 for h, w, *_ in t), len(t))
        if best is None or key < best[0]:
            best = (key, t)
        if key[0] == 0 and key[1] == 0:
            break
    return best[1]


def enclosed(M, maxh=6):
    from scipy import ndimage
    lab, n = ndimage.label(~M); out = np.zeros_like(M)
    for k in range(1, n + 1):
        r = lab == k; xs, ys = np.where(r)
        if xs.min() == 0 or ys.min() == 0 or xs.max() == M.shape[0] - 1 or ys.max() == M.shape[1] - 1:
            continue
        if r.sum() <= maxh:
            out |= r
    return out


def holefill(bs, caption, rng):
    if KEEP.search(caption):
        return bs
    Z = max(b[4] for b in bs) + 1; g = np.zeros((W, W, Z), bool)
    for h, w, x, y, z in bs:
        g[x:x + h, y:y + w, z] = True
    zs = int(np.argmax(g.sum((0, 1)))); add = np.zeros_like(g)
    add[:, :, zs] = enclosed(np.pad(g[:, :, zs], 1))[1:-1, 1:-1]
    for x in range(W):
        add[x, :, zs:] |= enclosed(np.pad(g[x, :, zs:], 1))[1:-1, 1:-1]
    for y in range(W):
        add[:, y, zs:] |= enclosed(np.pad(g[:, y, zs:], 1))[1:-1, 1:-1]
    add &= ~g
    out = list(bs)
    for z in range(Z):
        cells = {(int(a), int(b)) for a, b in zip(*np.where(add[:, :, z]))}
        if cells:
            t = tile_layer(cells, z, out, rng)
            if fl_count(out + t) <= fl_count(out):
                out += t
    return out


def realize(prefix, plan, caption, gt_h, rng):
    new, notes = [], []
    zl = max(b[4] for b in prefix)
    layers = sorted(plan.get("layers", []), key=lambda L: L["z"])
    for L in layers:
        z = int(L["z"])
        if z < zl or z >= min(W, gt_h + 4):
            notes.append(f"skip z={z}"); continue
        cells = set()
        for rc in L.get("rects", []):
            x0, x1, y0, y1 = [max(0, min(W - 1, int(v))) for v in rc]
            cells |= {(x, y) for x in range(min(x0, x1), max(x0, x1) + 1) for y in range(min(y0, y1), max(y0, y1) + 1)}
        cells -= occ(prefix + new, z)
        if cells:
            new += tile_layer(cells, z, prefix + new, rng)
    full = holefill(prefix + new, caption, rng)
    cont = full[len(prefix):]
    cont = sorted(cont, key=lambda b: (b[4], -b[2], -b[3]))
    return cont, notes


def checks(prefix, cont, gt):
    full = prefix + cont
    return dict(n_new=len(cont), floating=fl_count(full), small_share=round(sum(h * w <= 2 for h, w, *_ in cont) / max(1, len(cont)), 3),
                height=max(b[4] for b in full) + 1, gt_height=max(b[4] for b in gt) + 1, n_total=len(full), gt_n=len(gt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", type=int)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "runs" / "pilot"))
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    R = [json.loads(l) for l in open(HERE / "train_prefix.jsonl")]
    GT = {u: P(t) for u, t in json.load(open(HERE / "gt_by_uid.json")).items()}
    ids = a.ids or random.Random(a.seed).sample(range(len(R)), a.n)
    od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
    summ = []
    for k in ids:
        r = R[k]; gt = GT[r['uid']]; pb = P(r['prefix_txt']); rng = random.Random(k)
        prompt = build_prompt(r, gt)
        if a.dry:
            print(SYSTEM, "\n\n", prompt); continue
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        rec = dict(id=k, uid=r['uid'], caption=r['caption'], prompt=prompt, attempts=[])
        for att in range(a.retries + 1):
            raw, usage = call_llm(msgs, a.model, a.temperature)
            try:
                plan = json.loads(raw); cont, notes = realize(pb, plan, r['caption'], max(b[4] for b in gt) + 1, rng)
                ck = checks(pb, cont, gt)
            except Exception as e:  # noqa: BLE001
                plan, cont, notes, ck = None, [], [f"parse/realize error: {e}"], dict(floating=-1)
            rec["attempts"].append(dict(raw=raw, usage=usage, plan=plan, notes=notes, checks=ck, repair_txt=TXT(cont)))
            ok = ck.get("floating") == 0 and cont and ck["height"] <= ck["gt_height"] + 3
            print(k, "attempt", att, ck, notes[:3], flush=True)
            if ok:
                break
            fb = (f"Your plan gave {ck.get('floating')} floating cells / height {ck.get('height')} (GT {ck.get('gt_height')}). "
                  "Fix it: make sure every new rectangle overlaps a supported cell in the layer below, and stay near the GT height. JSON only.")
            msgs += [{"role": "assistant", "content": raw}, {"role": "user", "content": fb}]
        best = rec["attempts"][-1]
        rec.update(repair_txt=best["repair_txt"], checks=best["checks"], prefix_txt=r['prefix_txt'],
                   chosen_txt=r['chosen_txt'], rejected_txt=r['rejected_txt'], gt_txt=TXT(gt))
        json.dump(rec, open(od / f"{k}.json", "w"), indent=1)
        summ.append(dict(id=k, n_attempts=len(rec["attempts"]), **best["checks"]))
    if not a.dry:
        json.dump(summ, open(od / "summary.json", "w"), indent=1)
        print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
