"""FVB pilot cut list + partial joint-chosen pass rate (AI-generated, Claude, 2026-12-01; see AI_USE_LOG.md). 0 GPU.
Usage: python3 -I fvb_cuts.py <samples jsonl files...>   needs shape_cut.py outputs (priors.json, per_sample.jsonl) in this folder.
V_phys cut = first_flagged_idx_strict (Gurobi tol0, full-build analysis; prefix = bricks[:idx]). V_shape = leg-top / mid-leg (tables, P10-P90 viol, no_top excluded).
DSG per-sample scores: read dsg/results/h2/*.jsonl if present (not yet) -> adds DSG>=.8 term."""
import json, sys, glob, random, re, collections, os
B = "/mnt/project-files/brickgpt-project/"; O = B + "notes/shape_cut/"
leak = set(open(B + "notes/speedup_review/pool_leak_drop_prefix_ids.txt").read().split())
pri = json.load(open(O + "priors.json")); shp = {r["sample_id"]: r for r in map(json.loads, open(O + "per_sample.jsonl"))}
S = {}
for f in sorted(sys.argv[1:]):
    for l in open(f): r = json.loads(l); S[r["sample_id"]] = r
pool = {}
for l in open(B + "harvest2/pool_new_captions.jsonl"):
    d = json.loads(l)
    if d["prefix_id"] in {r["prefix_id"] for r in S.values()}: pool[d["prefix_id"]] = d
S = {k: v for k, v in S.items() if v["prefix_id"] not in leak and int(v["prefix_len"]) == 0}
def lines(r): return [l for l in r["continuation_txt"].strip().splitlines() if l.strip()]
def z(l): return int(re.match(r".*\(-?\d+,-?\d+,(-?\d+)\)", l).group(1))
cat = lambda r: pool[r["prefix_id"]]["category"]
dsg = {}
for f in glob.glob(B + "dsg/results/h2/dsg_h2_deepseek.jsonl"):
    for l in open(f): x = json.loads(l); dsg[x.get("sample_id")] = x
# ---- partial joint pass rate (eos samples)
lo, hi = pri["leg_frac"]["P25"], pri["leg_frac"]["P75"]; alo, ahi = pri["aspect"]["P25"], pri["aspect"]["P75"]
def prop_ok(band, sid, r):
    s = shp.get(sid)
    if cat(r) != "04379243": return True          # chairs: no proportion rule
    if not s or s["leg_frac"] is None: return False
    a, b, c, d = (pri["leg_frac"]["P25"], pri["leg_frac"]["P75"], pri["aspect"]["P25"], pri["aspect"]["P75"]) if band == "p25_75" else (pri["leg_frac"]["P10"], pri["leg_frac"]["P90"], pri["aspect"]["P10"], pri["aspect"]["P90"])
    return a <= s["leg_frac"] <= b and c <= s["aspect"] <= d
def ok_dsg(sid): return None if sid not in dsg else (float(dsg[sid]["score"]) >= .8 and bool(dsg[sid]["q1"]))
rate = {}
for c in ("all", "04379243", "03001627"):
    rs = [(k, r) for k, r in S.items() if c == "all" or cat(r) == c]
    base = [(k, r) for k, r in rs if r["stop_reason"] == "eos" and r["stable_strict"]]
    t = {"samples": len(rs), "stable_tol0_eos": len(base)}
    for band in ("p25_75", "p10_90"):
        t["+prop_" + band] = sum(prop_ok(band, k, r) for k, r in base)
    rate[c] = t
rate["note"] = "pass = stable tol0 + EOS (not truncated) + table proportion band (chairs exempt); DSG>=.8 & Q1 term NOT yet applied (no per-sample DSG in dsg/results/h2/); dsg_files=%d" % len(dsg)
# joint pass incl. DSG>=.8 and Q1 (only eos samples that have a DSG row)
for band in ("p25_75", "p10_90"):
    for c in ("all", "04379243", "03001627"):
        eo = [(k, r) for k, r in S.items() if r["stop_reason"] == "eos" and k in dsg and (c == "all" or cat(r) == c)]
        pas = [(k, r) for k, r in eo if r["stable_strict"] and prop_ok(band, k, r) and ok_dsg(k)]
        rate[f"JOINT_{band}_{c}"] = {"eos_with_dsg": len(eo), "pass": len(pas), "rate": round(len(pas) / max(1, len(eo)), 3), "captions_with_pass": len({r["prefix_id"] for k, r in pas}), "captions": len({r["prefix_id"] for k, r in eo})}
# per-caption: does any sample pass?
bycap = collections.defaultdict(list)
for k, r in S.items(): bycap[r["prefix_id"]].append((k, r))
for band in ("p25_75", "p10_90"):
    rate["captions_with_>=1_pass_" + band] = sum(any(r["stop_reason"] == "eos" and r["stable_strict"] and prop_ok(band, k, r) for k, r in v) for v in bycap.values()); 
rate["captions_total"] = len(bycap)
json.dump(rate, open(O + "joint_pass_partial.json", "w"), indent=1)
# ---- cut list
rng = random.Random(0); cuts = []; used = set()
# shape: tables with P10-P90 violation (not only no_top) and a cut
cand = {}
for k, s in shp.items():
    if s["prefix_id"] in leak or k not in S: continue
    kinds = [x for x in s["viol"]["p10_90"] if x != "no_top"]
    if s["cuts"] and kinds: cand.setdefault(s["prefix_id"], []).append((k, s, kinds))
for pid in sorted(cand, key=lambda p: (rng.random())):
    if len([c for c in cuts if c["type"] == "shape"]) >= 20: break
    k, s, kinds = sorted(cand[pid], key=lambda x: x[0])[0]
    if s["top_z"] < 2: continue
    r = S[k]; L = lines(r)
    for name, cz in s["cuts"].items():
        zs = [z(l) for l in L]; tgt = cz + min(zs)
        n = next((i for i, v in enumerate(zs) if v >= tgt), None)
        if n is None or n < 1 or any(v < tgt for v in zs[n:]): continue   # require layer-ordered build
        cuts.append(dict(cut_id=f"{pid}:{k}:{name}", type="shape", cut_kind=name, prefix_id=pid, caption=r["caption"], category=cat(r), source_sample=k, source_stop=r["stop_reason"], source_stable=bool(r["stable_strict"]), viol=kinds, cut_layer=cz, cut_n_bricks=n, prefix_txt="\n".join(L[:n]) + "\n"))
    used.add(pid)
# phys: unstable (any category), first flagged idx>=1; one per caption; prefer eos
ph = []
for pid, v in bycap.items():
    if pid in used: continue
    c = [(k, r) for k, r in v if r["first_flagged_idx_strict"] is not None and not r["stable_strict"] and int(r["first_flagged_idx_strict"]) >= 1]
    c.sort(key=lambda x: (x[1]["stop_reason"] != "eos", x[0]))
    if c: ph.append((pid, c[0]))
rng.shuffle(ph)
tab = [x for x in ph if cat(x[1][1]) == "04379243"]; ch = [x for x in ph if cat(x[1][1]) == "03001627"]
pick = ch[:15] + tab[:15]; pick = (pick + [x for x in ph if x not in pick])[:30]
for pid, (k, r) in pick:
    i = int(r["first_flagged_idx_strict"]); L = lines(r)
    cuts.append(dict(cut_id=f"{pid}:{k}:phys", type="phys", cut_kind="first_unstable", prefix_id=pid, caption=r["caption"], category=cat(r), source_sample=k, source_stop=r["stop_reason"], source_stable=False, cut_n_bricks=i, first_flagged_idx=i, n_source_bricks=len(L), prefix_txt="\n".join(L[:i]) + "\n"))
open(O + "pilot_cuts.jsonl", "w").write("\n".join(json.dumps(c) for c in cuts))
sm = collections.Counter((c["type"], c["category"]) for c in cuts)
print(json.dumps(rate, indent=1)); print(dict(sm), "distinct captions", len({c["prefix_id"] for c in cuts}), "total cuts", len(cuts), "avail phys captions", len(ph), "chairs", len(ch), "tables", len(tab))
