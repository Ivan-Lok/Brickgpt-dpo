"""FVB pilot gate evaluation (AI-generated, Claude, 2026-12-01; see AI_USE_LOG.md). 0 GPU.
Usage: python3 -I fvb_gate.py <pilot_dir> <out_dir> <jMAX: 4|6> [dsg_mode: strict|optimistic]"""
import json, re, sys, glob, math, random, collections
import numpy as np
B = "/mnt/project-files/brickgpt-project/"
PILOT, OUT = sys.argv[1], sys.argv[2]
SRCDIR = sys.argv[3]
BOX_H = 54.7 / 60
exec(open(B + "notes/shape_cut/shape_fn.py").read()) if False else None
def parse(t): return [tuple(map(int, m.groups())) for l in t.strip().splitlines() if (m := re.match(r"(\d+)x(\d+) \((-?\d+),(-?\d+),(-?\d+)\)", l.strip()))]
def shape(b):
    z0 = min(t[4] for t in b); H = max(t[4] for t in b) - z0 + 1
    cells = [set() for _ in range(H)]
    for dx, dy, x, y, z in b:
        for i in range(dx):
            for j in range(dy): cells[z - z0].add((x + i, y + j))
    area = np.array([len(c) for c in cells]); allc = set().union(*cells)
    X = max(c[0] for c in allc) - min(c[0] for c in allc) + 1; Y = max(c[1] for c in allc) - min(c[1] for c in allc) + 1
    top = None
    for z in range(1, H):
        if area[z] >= 2 * area[z - 1] and area[z] >= 0.4 * area.max(): top = z; break
    return dict(H=int(H), aspect=float(H / math.sqrt(X * Y)), leg_frac=(top / H if top is not None else None))
pri = json.load(open(B + "notes/shape_cut/priors.json"))
BAND = {"p25_75": (pri["leg_frac"]["P25"], pri["leg_frac"]["P75"], pri["aspect"]["P25"], pri["aspect"]["P75"]),
        "p10_90": (pri["leg_frac"]["P10"], pri["leg_frac"]["P90"], pri["aspect"]["P10"], pri["aspect"]["P90"])}
def inband(s, band):
    if s["leg_frac"] is None: return False
    a, b, c, d = BAND[band]; return a <= s["leg_frac"] <= b and c <= s["aspect"] <= d
TABLE = "04379243"
P = {p["prefix_id"]: p for p in map(json.loads, open(B + "notes/shape_cut/fvb_pilot_pool.jsonl"))}
CHK = {c["prefix_id"]: c for c in map(json.loads, open(PILOT + "/prefix_check.jsonl"))}
SRC = {}
for f in glob.glob(SRCDIR + "/**/*.jsonl", recursive=True):
    for l in open(f): r = json.loads(l); SRC[r["sample_id"]] = r
DSG = {}
for l in open(B + "dsg/results/h2/dsg_h2_deepseek.jsonl"): x = json.loads(l); DSG[x["sample_id"]] = x
SM = [json.loads(l) for f in sorted(glob.glob(PILOT + "/samples_*_w?.jsonl")) for l in open(f)]
def dsg_ok(sid):
    x = DSG.get(sid)
    return None if x is None else (float(x["score"]) >= .8 and bool(x["q1"]))
def toks(t): return len(re.findall(r"\d+|[A-Za-z]+|[(),\n]", t))   # proxy for tokens (no tokenizer offline)
def mk(pid, kind, sid, full_txt, suffix_txt, stop, stable, n_prefix):
    b = parse(full_txt); s = shape(b)
    return dict(sid=sid, kind=kind, full_txt=full_txt, suffix_txt=suffix_txt, stop=stop, stable=bool(stable), n_full=len(b), H=s["H"], shp=s,
                n_suffix=len(parse(suffix_txt)), tok_suffix=toks(suffix_txt), trunc=stop in ("height", "cap"), eos=(stop == "eos"), dsg=dsg_ok(sid),
                dsg_score=(DSG[sid]["score"] if sid in DSG else None))
def cands(pid, maxj):
    p = P[pid]; out = []
    for s in SM:
        if s["prefix_id"] != pid or s["j"] >= maxj: continue
        out.append(mk(pid, "sib", s["sample_id"], p["prefix_txt"] + s["continuation_txt"], s["continuation_txt"], s["stop_reason"], s["stable_strict"], p["prefix_len"]))
    so = SRC[p["source_sample"]]; L = [l for l in so["continuation_txt"].strip().splitlines() if l.strip()]
    n = p["cut_n_bricks"]; pre = "\n".join(L[:n]) + "\n"
    assert pre == p["prefix_txt"], pid
    out.append(mk(pid, "orig", p["source_sample"], so["continuation_txt"], "\n".join(L[n:]) + "\n", so["stop_reason"], so["stable_strict"], n))
    return out
def is_chosen(c, cat, mode):
    if not (c["stable"] and c["eos"]): return False
    if cat == TABLE and not inband(c["shp"], "p25_75"): return False
    d = c["dsg"]
    if d is None: return True if mode == "optimistic" else False
    return d
def is_rej(c, cat):
    if not c["stable"] or c["trunc"]: return True
    return cat == TABLE and not inband(c["shp"], "p10_90")
def rej_reason(c, cat):
    r = []
    if not c["stable"]: r.append("unstable")
    if c["trunc"]: r.append(c["stop"])
    if cat == TABLE and not inband(c["shp"], "p10_90"): r.append("prop")
    return "+".join(r)
def pclass(pid):
    p, c = P[pid], CHK[pid]; ns = SRC[p["source_sample"]]["n_bricks"]
    if p["prefix_len"] < 5 or p["prefix_len"] < 0.1 * ns: return "near-scratch"
    if c["floating_idx"]: return "floating"
    if not c["stable_tol0"]: return "gurobi-unstable"
    return "clean"
def run(maxj, mode):
    rows = []; pairs = []
    for pid, p in P.items():
        cs = cands(pid, maxj); cat = p["category"]
        ch = [c for c in cs if is_chosen(c, cat, mode)]; rj = [c for c in cs if is_rej(c, cat)]
        # greedy: pairs closest to ratio 1, distinct samples, max 2
        el = sorted(((abs(math.log(a["n_full"] / b["n_full"])), a["sid"], b["sid"], a, b) for a in ch for b in rj if a is not b and .8 <= a["n_full"] / b["n_full"] <= 1.25), key=lambda x: x[:3])
        used = set(); sel = []
        for _, _, _, a, b in el:
            if a["sid"] in used or b["sid"] in used: continue
            sel.append((a, b)); used |= {a["sid"], b["sid"]}
            if len(sel) == 2: break
        sib = [c for c in cs if c["kind"] == "sib"]
        excl = (CHK[pid]["first_flagged_idx_strict"] == 0 and p["type"] == "phys")
        rows.append(dict(pid=pid, type=p["type"], cat=cat, pclass=pclass(pid), excluded_ff0=excl, n_chosen=len(ch), n_eligible_pairs=len(el), n_pairs=len(sel),
                         n_sib=len(sib), n_trunc=sum(c["trunc"] for c in sib), caption_key=p["source_prefix_id"], ch_pending=sum(1 for c in cs if c["stable"] and c["eos"] and (cat != TABLE or inband(c["shp"], "p25_75")) and c["dsg"] is None)))
        for a, b in sel:
            pairs.append(dict(pid=pid, type=p["type"], cat=cat, pclass=pclass(pid), excluded_ff0=excl, chosen=a, rejected=b, rej_trunc=b["trunc"], rej_reason=rej_reason(b, cat)))
    return rows, pairs
def summarize(rows, pairs, label, pred):
    R = [r for r in rows if pred(r)]; PR = [q for q in pairs if pred(q)]
    caps = {r["caption_key"] for r in R if r["type"] == "shape" and r["n_chosen"] > 0}
    return dict(label=label, cuts=len(R), cuts_ge1_chosen=sum(r["n_chosen"] > 0 for r in R), cuts_ge1_pair=sum(r["n_pairs"] > 0 for r in R), pairs=len(PR),
                pairs_per_boxh=round(len(PR) / BOX_H, 1), trunc_rate=round(sum(r["n_trunc"] for r in R) / max(1, sum(r["n_sib"] for r in R)), 3),
                pairs_trunc_rej=sum(q["rej_trunc"] for q in PR), pending_dsg_chosen_cands=sum(r["ch_pending"] for r in R),
                shape_caps_with_chosen=len(caps), shape_caps=len({r["caption_key"] for r in R if r["type"] == "shape"}))
if __name__ == "__main__":
    res = {}
    for maxj in (4, 6):
        for mode in ("strict", "optimistic"):
            rows, pairs = run(maxj, mode)
            valid = lambda r: r["pclass"] != "near-scratch" and not r["excluded_ff0"]
            tab = []
            for ty in ("phys", "shape", None):
                for cat in (None, "03001627", TABLE):
                    if ty == "shape" and cat == "03001627": continue
                    tab.append(summarize(rows, pairs, f"type={ty} cat={cat}", lambda r, ty=ty, cat=cat: valid(r) and (ty is None or r["type"] == ty) and (cat is None or r["cat"] == cat)))
            for pc in ("clean", "floating", "gurobi-unstable", "near-scratch"):
                for ty in (None, "phys", "shape"):
                    tab.append(summarize(rows, pairs, f"class={pc} type={ty}", lambda r, pc=pc, ty=ty: r["pclass"] == pc and (ty is None or r["type"] == ty) and (pc == "near-scratch" or not r["excluded_ff0"])))
            tab.append(summarize(rows, pairs, "ALL cuts incl near-scratch & ff0", lambda r: True))
            res[f"j<{maxj}+orig|{mode}"] = tab
    json.dump(res, open(OUT + "/gate_tables.json", "w"), indent=1)
    for k, tab in res.items():
        print("==", k)
        for t in tab: print(t)
