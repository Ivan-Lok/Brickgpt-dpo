"""FVB pilot 2 evaluation, frozen v2 rules (AI-generated, Claude, 2026-12-01; see AI_USE_LOG.md). 0 GPU."""
import json, re, glob, math, collections, itertools, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
B = "/mnt/project-files/brickgpt-project/"; N = B + "notes/shape_cut/"; OUT = B + "notes/fvb_pilot2/"; WALL_H = 3247 / 3600
SCR = sys.argv[1]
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
pri = json.load(open(N + "priors.json")); TABLE = "04379243"
B25 = (pri["leg_frac"]["P25"], pri["leg_frac"]["P75"], pri["aspect"]["P25"], pri["aspect"]["P75"]); B10 = (pri["leg_frac"]["P10"], pri["leg_frac"]["P90"], pri["aspect"]["P10"], pri["aspect"]["P90"])
def inband(s, bd):
    if s["leg_frac"] is None: return False
    a, b, c, d = bd; return a <= s["leg_frac"] <= b and c <= s["aspect"] <= d
def dist(c, cat):
    if cat != TABLE: return 0.0
    s = c["shp"]
    if s["leg_frac"] is None: return 1.0
    a, b, cc, dd = B25; dx = max(a - s["leg_frac"], 0, s["leg_frac"] - b); dy = max(cc - s["aspect"], 0, s["aspect"] - dd)
    return min(1.0, math.hypot(dx, dy))
P = {}; CHK = {}; SM = collections.defaultdict(list)
for t in ("chairs", "tables"):
    for l in open(N + f"fvb_pilot2_{t}_clean.jsonl"): p = json.loads(l); p["pool"] = t; P[p["prefix_id"]] = p
    for l in open(N + f"prefix_check_pilot2_{t}.jsonl"): c = json.loads(l); CHK[c["prefix_id"]] = c
    for f in glob.glob(f"{SCR}/p2/fvb_pilot2_{t}/samples_*.jsonl"):
        for l in open(f): s = json.loads(l); SM[s["prefix_id"]].append(s)
SRC = {}
for f in glob.glob(SCR + "/src2/*.jsonl") + glob.glob(SCR + "/s3/src/**/*.jsonl", recursive=True):
    for l in open(f): r = json.loads(l); SRC[r["sample_id"]] = r
DSG = {}
for l in open(B + "dsg/results/h2/dsg_h2_deepseek.jsonl"): x = json.loads(l); DSG[x["sample_id"]] = x
def dsg_ok(sid): x = DSG.get(sid); return None if x is None else (float(x["score"]) >= .8 and bool(x["q1"]))
def toks(t): return len(re.findall(r"\d+|[A-Za-z]+|[(),\n]", t))
def mk(sid, kind, full, suf, stop, stable, cap18=False, stable_tol=None):
    b = parse(full); s = shape(b); tr = stop in ("height", "cap")
    return dict(stable_tol=(None if stable_tol is None else bool(stable_tol)), sid=sid, kind=kind, suffix_txt=suf, stop=stop, stable=bool(stable), n_full=len(b), H=s["H"], shp=s, n_suffix=len(parse(suf)), tok_suffix=toks(suf), trunc=tr, eos=stop == "eos", dsg=dsg_ok(sid), dsg_score=DSG[sid]["score"] if sid in DSG else None)
CACHE = {}
def cands(pid):
    if pid in CACHE: return CACHE[pid]
    p = P[pid]; out = []
    for s in sorted(SM[pid], key=lambda s: s["j"]):
        if s["j"] < 4: out.append(mk(s["sample_id"], "sib", p["prefix_txt"] + s["continuation_txt"], s["continuation_txt"], s["stop_reason"], s["stable_strict"], stable_tol=s.get("stable_tol")))
    so = SRC[p["source_sample"]]; L = [l for l in so["continuation_txt"].strip().splitlines() if l.strip()]; n = p["prefix_len"]
    assert "\n".join(L[:n]) + "\n" == p["prefix_txt"], pid
    out.append(mk(p["source_sample"], "orig", so["continuation_txt"], "\n".join(L[n:]) + "\n", so["stop_reason"], so["stable_strict"], stable_tol=so.get("stable_tol")))
    for c in out: c["d"] = dist(c, p["category"]); c["pid"] = pid
    CACHE[pid] = out; return out
def pclass(pid):
    p = P[pid]
    if p["near_scratch"] or p["prefix_len"] < 5 or p["prefix_len"] < 0.1 * p["n_source_bricks"]: return "near-scratch"
    c = CHK[pid]
    return "floating" if c["floating_idx"] else ("gurobi-unstable" if not c["stable_tol0"] else "clean")
def trunc_of(c, cap18):
    return c["trunc"] or (cap18 and c["H"] > 18 and c["pid"] and P[c["pid"]]["category"] == TABLE)
TIGHT = False
def pairs(rule, cap18=False, dsg_floor=True, ratio=True, dmode=True, maxper=2):
    out = []
    for pid, p in P.items():
        if pclass(pid) == "near-scratch": continue
        cs = cands(pid); cat = p["category"]
        for c in cs: c["tr"] = trunc_of(c, cap18)
        dfl = (lambda c: c["dsg"] is True) if dsg_floor else (lambda c: True)
        if p["type"] == "phys":
            ch = [c for c in cs if c["stable"] and c["eos"] and not c["tr"] and dfl(c)]
            rj = [c for c in cs if (not c["stable"] and c["eos"] and (not TIGHT or c["stable_tol"] is False)) or c["tr"]]
            okp = (lambda a, b: a["d"] <= b["d"] + 0.02) if dmode else (lambda a, b: True)
        else:
            ch = [c for c in cs if c["stable"] and c["eos"] and not c["tr"] and c["dsg"] is True]
            rj = [c for c in cs if c["stable"] and c["eos"] and not c["tr"] and c["dsg"] is True and not inband(c["shp"], B10)]
            okp = (lambda a, b: a["d"] <= 0.7 * b["d"]) if dmode else (lambda a, b: True)
        el = sorted(((abs(math.log(a["n_full"] / b["n_full"])), a["sid"], b["sid"], a, b) for a in ch for b in rj if a is not b and okp(a, b) and (not ratio or .8 <= a["n_full"] / b["n_full"] <= 1.25)), key=lambda x: x[:3])
        used = set(); k = 0
        for _, _, _, a, b in el:
            if a["sid"] in used or b["sid"] in used: continue
            out.append((pid, a, b)); used |= {a["sid"], b["sid"]}; k += 1
            if k == maxper: break
    return out
def probe(prs):
    if len(prs) < 6: return "n<6"
    g = np.array([hash(p) % 10**6 for p, _, _ in prs]); res = {}
    for fn, f in {"tok": lambda a, b: a["tok_suffix"] - b["tok_suffix"], "bricks": lambda a, b: a["n_full"] - b["n_full"], "height": lambda a, b: a["H"] - b["H"]}.items():
        d = np.array([f(a, b) for _, a, b in prs], float); sd = d.std() or 1
        X = np.concatenate([d, -d])[:, None] / sd; y = np.concatenate([np.ones(len(d)), np.zeros(len(d))]); gg = np.concatenate([g, g]); acc = []
        for tr, te in GroupKFold(min(5, len(set(g)))).split(X, y, gg): acc.append((LogisticRegression(fit_intercept=False).fit(X[tr], y[tr]).predict(X[te]) == y[te]).mean())
        res[fn] = round(float(np.mean(acc)), 2)
    return res
cat_name = lambda pid: "table" if P[pid]["category"] == TABLE else "chair"
def summ(pr, label, cuts_pred=lambda pid: True):
    cuts = [pid for pid in P if pclass(pid) != "near-scratch" and cuts_pred(pid)]
    r = {"label": label, "pairs": len(pr), "pairs_per_boxh": round(len(pr) / WALL_H, 1), "chair_pairs": sum(cat_name(p) == "chair" for p, _, _ in pr), "table_pairs": sum(cat_name(p) == "table" for p, _, _ in pr),
         "rej_trunc_share": round(sum(trunc_of(b, False) or b["tr"] for _, _, b in pr) / max(1, len(pr)), 2), "distinct_captions_with_pair": len({P[p]["source_prefix_id"] for p, _, _ in pr}),
         "mean_d_chosen": round(float(np.mean([a["d"] for _, a, _ in pr])), 3) if pr else None, "mean_d_rejected": round(float(np.mean([b["d"] for _, _, b in pr])), 3) if pr else None}
    for ty in ("phys", "shape"):
        for cat in ("chair", "table"):
            cc = [pid for pid in cuts if P[pid]["type"] == ty and cat_name(pid) == cat]
            if cc: r[f"{ty}/{cat}"] = f"{len({p for p,_,_ in pr if p in cc})}/{len(cc)} cuts with pair ({sum(1 for p,_,_ in pr if p in cc)} pairs)"
    ph = [pid for pid in cuts if P[pid]["type"] == "phys"]; r["phys_cuts_with_pair_frac"] = round(len({p for p, _, _ in pr if p in ph}) / max(1, len(ph)), 3)
    sc = {P[p]["source_prefix_id"] for p in cuts if P[p]["type"] == "shape"}; r["shape_captions_with_pair"] = f"{len({P[p]['source_prefix_id'] for p,_,_ in pr if P[p]['type']=='shape'})}/{len(sc)}"
    r["probe_cv_acc"] = probe(pr); return r
if __name__ == "__main__":
    R = {}
    R["n_cuts"] = collections.Counter((P[p]["pool"], P[p]["type"], P[p]["cut_kind"], pclass(p)) for p in P)
    R["n_cuts"] = {str(k): v for k, v in R["n_cuts"].items()}
    for tag, kw in {"v2_as_run": dict(), "v2_cap18": dict(cap18=True)}.items():
        pr = pairs("v2", **kw)
        R[tag] = summ(pr, tag)
        if tag == "v2_as_run":
            R[tag + "_clean_only"] = summ([x for x in pr if pclass(x[0]) == "clean"], tag + " clean-prefix only", lambda pid: pclass(pid) == "clean")
            V2 = pr
        if tag == "v2_cap18": V2c = pr
    # truncation rate per pool (siblings only)
    for cap in (False, True):
        for pool in ("chairs", "tables"):
            ss = [c for pid in P if P[pid]["pool"] == pool and pclass(pid) != "near-scratch" for c in cands(pid) if c["kind"] == "sib"]
            for c in ss: c["tr"] = trunc_of(c, cap)
            R[f"trunc_rate_{pool}_{'cap18' if cap else 'as_run'}"] = round(sum(c["tr"] for c in ss) / len(ss), 3)
    # stab-h2
    sh = pairs("v2", dsg_floor=False); R["stab_h2"] = summ(sh, "stab-h2 (phys only; no DSG floor)")
    sh_phys = [x for x in sh if P[x[0]]["type"] == "phys"]; R["stab_h2"]["phys_pairs_only"] = len(sh_phys)
    v2_phys = [x for x in V2 if P[x[0]]["type"] == "phys"]; R["stab_h2"]["v2_phys_pairs"] = len(v2_phys); R["stab_h2"]["removed_by_dsg_floor"] = len(sh_phys) - len(v2_phys)
    R["stab_h2_cap18"] = summ(pairs("v2", dsg_floor=False, cap18=True), "stab-h2 cap18")
    # d-rule vs ratio removal (raw candidate pairs; same selection of chosen/rejected, before per-cut cap)
    def removal(tyfilter):
        tot = d_ok = r_ok = both = 0
        for pid, p in P.items():
            if pclass(pid) == "near-scratch" or not tyfilter(p): continue
            cs = cands(pid); cat = p["category"]
            for c in cs: c["tr"] = trunc_of(c, False)
            if p["type"] == "phys":
                ch = [c for c in cs if c["stable"] and c["eos"] and not c["tr"] and c["dsg"] is True]; rj = [c for c in cs if (not c["stable"] and c["eos"]) or c["tr"]]; okp = lambda a, b: a["d"] <= b["d"] + 0.02
            else:
                ch = [c for c in cs if c["stable"] and c["eos"] and not c["tr"] and c["dsg"] is True]; rj = [c for c in ch if not inband(c["shp"], B10)]; okp = lambda a, b: a["d"] <= 0.7 * b["d"]
            for a in ch:
                for b in rj:
                    if a is b: continue
                    tot += 1; dd = okp(a, b); rr = .8 <= a["n_full"] / b["n_full"] <= 1.25; d_ok += dd; r_ok += rr; both += dd and rr
        return dict(candidate_pairs=tot, pass_d=d_ok, pass_ratio=r_ok, pass_both=both, removed_by_d_only=tot and (r_ok - both), removed_by_ratio_only=d_ok - both, removed_by_either=tot - both)
    R["removal_phys_table"] = removal(lambda p: p["type"] == "phys" and p["category"] == TABLE)
    R["removal_phys_chair"] = removal(lambda p: p["type"] == "phys" and p["category"] != TABLE)
    R["removal_shape_table"] = removal(lambda p: p["type"] == "shape")
    # table chosen candidates distribution
    ch = [c for pid in P if P[pid]["category"] == TABLE and pclass(pid) != "near-scratch" for c in cands(pid) if c["stable"] and c["eos"] and c["dsg"] is True]
    q = lambda v: [float(x) for x in np.percentile(v, [10, 25, 50, 75, 90])] if v else None
    R["table_chosen_cands"] = dict(n=len(ch), H_quantiles_P10_25_50_75_90=q([c["H"] for c in ch]), bricks_quantiles=q([c["n_full"] for c in ch]), GT_H_prior_P10_25_50_75_90=[pri["H_gt"][k] for k in ("P10", "P25", "P50", "P75", "P90")],
        share_in_P25_75_band=round(float(np.mean([inband(c["shp"], B25) for c in ch])), 2) if ch else None, share_in_P10_90_band=round(float(np.mean([inband(c["shp"], B10) for c in ch])), 2) if ch else None,
        share_no_top=round(float(np.mean([c["shp"]["leg_frac"] is None for c in ch])), 2) if ch else None, d_quantiles=q([c["d"] for c in ch]), H_gt18=sum(c["H"] > 18 for c in ch))
    allt = [c for pid in P if P[pid]["category"] == TABLE and pclass(pid) != "near-scratch" for c in cands(pid) if c["kind"] == "sib"]
    R["table_all_sib_H_quantiles"] = q([c["H"] for c in allt]); R["table_all_sib_H_gt18_share"] = round(float(np.mean([c["H"] > 18 for c in allt])), 3)
    # unstable-prefix finding
    tp = [json.loads(l) for l in open(N + "prefix_check_pilot2_tables.jsonl")]
    R["table_unstable_prefix_by_cut"] = {"unstable": sum(not c["stable_tol0"] for c in tp), "total": len(tp), "by_kind": dict(collections.Counter(re.sub(r"^.*__\d", "", c["prefix_id"]) for c in tp if not c["stable_tol0"]))}
    # dump pairs
    def dump(pr, fn, cap=False):
        L = []
        for i, (pid, a, b) in enumerate(pr):
            p = P[pid]; L.append(dict(pair_id=f"fvb2p2_{pid}_{i}", uid=p["uid"], variant="prefix", pair_kind="FVBv2_" + p["type"], caption=p["caption"], prefix_txt=p["prefix_txt"], chosen_txt=a["suffix_txt"], rejected_txt=b["suffix_txt"], chosen_eos=a["eos"], rejected_eos=b["eos"], n_w=a["n_suffix"], n_l=b["n_suffix"], prefix_len=p["prefix_len"], sample_id=a["sid"], rejected_sample_id=b["sid"], model="runs/final/models/prefix", cut_id=p["cut_id"], category=p["category"], cut_type=p["type"], cut_kind=p["cut_kind"], prefix_class=pclass(pid), rejected_truncated=bool(b["trunc"] or (cap and p["category"] == TABLE and b["H"] > 18)), rejected_stop=b["stop"], d_chosen=a["d"], d_rejected=b["d"], chosen_dsg_score=a["dsg_score"], brick_ratio_full=round(a["n_full"] / b["n_full"], 3), H_w=a["H"], H_l=b["H"], n_full_w=a["n_full"], n_full_l=b["n_full"]))
        open(OUT + fn, "w").write("\n".join(json.dumps(x) for x in L) + "\n")
    import os; os.makedirs(OUT, exist_ok=True)
    dump(V2, "fvb_pairs_v2_as_run.jsonl"); dump(V2c, "fvb_pairs_v2_cap18.jsonl", True); dump(sh_phys, "stab_h2_pairs.jsonl")
    json.dump(R, open(OUT + "pilot2_numbers.json", "w"), indent=1)
    print(json.dumps(R, indent=1))
