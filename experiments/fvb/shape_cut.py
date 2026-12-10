"""Step 0 shape-cut finder for tables (AI-generated, Claude, 2026-12-01; see AI_USE_LOG.md). 0 GPU, read-only on raw logs.
Usage: python3 -I shape_cut.py <samples_dir_or_files...>   (outputs to this folder)
Definitions (layer z = brick z coordinate; area[z] = occupied unit cells in layer z):
  top_z   = first z>=1 with area[z] >= 2*area[z-1] AND area[z] >= 0.4*max(area)  (tabletop / area-doubling layer); None if absent
  leg_frac= top_z / H   (H = number of layers)        aspect = H / sqrt(bbox footprint X*Y)
  cut_legtop = top_z (prefix = layers < top_z, i.e. last leg layer is top_z-1);  cut_mid = max(1, top_z//2)
Priors = train GT tables only (pool_new_captions, category table), minus leak list, fresh_test, eval rows (uid/caption/gt)."""
import json, re, sys, glob, collections, math
import numpy as np
B = "/mnt/project-files/brickgpt-project/"; OUT = B + "notes/shape_cut/"
TABLE = "04379243"
def parse(t):
    return [tuple(map(int, m.groups())) for l in t.strip().splitlines() if (m := re.match(r"(\d+)x(\d+) \((-?\d+),(-?\d+),(-?\d+)\)", l.strip()))]
def shape(b):
    if not b: return None
    z0 = min(t[4] for t in b); H = max(t[4] for t in b) - z0 + 1
    area = np.zeros(H, int); cells = [set() for _ in range(H)]
    for dx, dy, x, y, z in b:
        for i in range(dx):
            for j in range(dy): cells[z - z0].add((x + i, y + j))
    area = np.array([len(c) for c in cells])
    allc = set().union(*cells); X = max(c[0] for c in allc) - min(c[0] for c in allc) + 1; Y = max(c[1] for c in allc) - min(c[1] for c in allc) + 1
    top = None
    for z in range(1, H):
        if area[z] >= 2 * area[z - 1] and area[z] >= 0.4 * area.max(): top = z; break
    return dict(H=int(H), foot=int(X * Y), aspect=float(H / math.sqrt(X * Y)), top_z=top, leg_frac=(top / H if top is not None else None), n=len(b))
# ---- priors
excl_uid, excl_cap, excl_gt = set(), set(), set()
for r in json.load(open(B + "data/eval_dataset.json")): excl_uid.add(r["object_id"]); excl_cap.add(r["caption"])
for l in open(B + "fresh_test/fresh_test_200.jsonl"):
    r = json.loads(l); excl_uid.add(r["object_id"]); excl_cap.add(r["caption"]); excl_gt.add(r["gt_bricks"])
leak = set(open(B + "notes/speedup_review/pool_leak_drop_prefix_ids.txt").read().split())
pool = {}; ex = collections.Counter(); P = []
for l in open(B + "harvest2/pool_new_captions.jsonl"):
    d = json.loads(l); pool[d["prefix_id"]] = d
    if d["category"] != TABLE: continue
    if d["prefix_id"] in leak: ex["leak"] += 1; continue
    if d["uid"] in excl_uid or d["caption"] in excl_cap or d["gt_bricks"] in excl_gt: ex["eval/fresh"] += 1; continue
    s = shape(parse(d["gt_bricks"]))
    if s is None: continue
    s["prefix_id"] = d["prefix_id"]; P.append(s)
det = [s for s in P if s["top_z"] is not None]
q = lambda v, p: float(np.percentile(v, p))
pri = {"n_gt_tables_used": len(P), "excluded": dict(ex), "top_detected": len(det), "top_detect_rate": len(det) / len(P)}
for k in ["leg_frac", "aspect"]:
    v = [s[k] for s in (det if k == "leg_frac" else P)]; pri[k] = {f"P{p}": round(q(v, p), 4) for p in (10, 25, 50, 75, 90)} | {"n": len(v)}
pri["H_gt"] = {f"P{p}": q([s["H"] for s in P], p) for p in (10, 25, 50, 75, 90)}
pri["leg_layers_gt"] = {f"P{p}": q([s["top_z"] for s in det], p) for p in (10, 25, 50, 75, 90)}
json.dump(pri, open(OUT + "priors.json", "w"), indent=1)
# ---- samples
files = sys.argv[1:]; seen = {}
for f in sorted(files):
    for l in open(f):
        r = json.loads(l); seen[r["sample_id"]] = r      # dedupe cumulative syncs
rows = []; nd = 0
for r in seen.values():
    d = pool.get(r["prefix_id"])
    if d is None or d["category"] != TABLE: continue
    if r["prefix_id"] in leak: nd += 1; continue
    b = parse(r["continuation_txt"]) if not r.get("prefix_len") or int(r["prefix_len"]) == 0 else None
    s = shape(b) if b else None
    if s is None: continue
    grp = "early_stop" if r["stop_reason"] != "eos" else ("stable" if r["stable_strict"] else "unstable")
    lo, hi = pri["leg_frac"]["P10"], pri["leg_frac"]["P90"]; lo2, hi2 = pri["leg_frac"]["P25"], pri["leg_frac"]["P75"]
    alo, ahi, alo2, ahi2 = (pri["aspect"][k] for k in ("P10", "P90", "P25", "P75"))
    lf = s["leg_frac"]; rl = {}
    for tag, (a, b2, c, d2) in {"p10_90": (lo, hi, alo, ahi), "p25_75": (lo2, hi2, alo2, ahi2)}.items():
        v = []
        if lf is None: v.append("no_top")
        elif lf < a: v.append("leg_short")
        elif lf > b2: v.append("leg_long")
        if s["aspect"] < c: v.append("flat")
        elif s["aspect"] > d2: v.append("tall")
        rl[tag] = v
    cuts = None if s["top_z"] is None else {"leg_top": s["top_z"], "mid_leg": max(1, s["top_z"] // 2)}
    rows.append(dict(sample_id=r["sample_id"], prefix_id=r["prefix_id"], caption=r["caption"], grp=grp, stop=r["stop_reason"], **s, viol=rl, cuts=cuts,
                     gt_height=int(d["gt_height"]), gt_n=int(d["gt_n"])))
json.dump(rows, open(OUT + "per_sample.jsonl", "w"), indent=0) if False else open(OUT + "per_sample.jsonl", "w").write("\n".join(json.dumps(x) for x in rows))
rep = {"samples_total_unique": len(seen), "table_samples_used": len(rows), "dropped_leak_samples": nd}
for band in ("p10_90", "p25_75"):
    t = {}
    for g in ("stable", "unstable", "early_stop", "ALL"):
        rs = [r for r in rows if g == "ALL" or r["grp"] == g]; caps = {r["prefix_id"] for r in rs}
        vs = [r for r in rs if r["viol"][band]]; vc = {r["prefix_id"] for r in vs}
        kinds = collections.Counter(k for r in vs for k in r["viol"][band])
        t[g] = {"samples": len(rs), "viol_samples": len(vs), "captions": len(caps), "viol_captions_distinct": len(vc), "viol_kinds_samples": dict(kinds),
                "viol_with_cut_found": len({r["prefix_id"] for r in vs if r["cuts"]})}
    rep[band] = t
rep["tables_by_capgroup_p10_90_exclusive"] = {}
rep["note_no_top_excl"] = "viol_with_cut_found counts violating captions where a leg-top was detected (cut possible); 'no_top' samples have no cut."
json.dump(rep, open(OUT + "report.json", "w"), indent=1)
print(json.dumps(pri, indent=1)); print(json.dumps(rep, indent=1))
