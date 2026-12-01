"""FVB full-run cut list (AI-generated, Claude, 2026-12-01; see AI_USE_LOG.md). 0 GPU, read-only on raw logs.
Refresh: python3 -I fvb_full_cuts.py            (downloads {east,west}/fs/.../harvest2/h2ep2/samples_*.jsonl from S3 via boto3,
                                                 needs AWS_* env + BRICKGPT_BUCKET; or pass --samples_dir with local copies)
Out: fvb_full_pool_v2.jsonl (v1 kept untouched: pilot 2 was cut from it) (sampler pool format = fvb_pilot_pool.jsonl + extra tag fields), fvb_full_report_v2.json
Rules: source = eos h2ep2 builds, leak list removed, pilot (source_sample,type) cuts removed, dedupe (uid,prefix_txt).
 phys : k = first_flagged_idx_strict, walk back to latest k whose bricks[:k] is fully grounded (edit_pairs.grounded); k>=1.
        Gurobi prefix check NOT run here (no Gurobi) -> needs_gurobi_prefix_check=true on every phys cut.
 shape: tables only, P10-P90 violation (no_top alone excluded). tall (aspect>P90) -> single cut at layer count
        round(aspect_P25*sqrt(foot)); other violators -> leg_top + mid_leg (needs top_z>=2). Layer-ordered builds only.
 near_scratch = prefix <5 bricks or <10% of source build."""
import argparse, glob, json, math, os, re, collections, random, tempfile
import numpy as np
B = "/mnt/project-files/brickgpt-project/"; O = B + "notes/shape_cut/"
ap = argparse.ArgumentParser(); ap.add_argument("--samples_dir"); ap.add_argument("--out", default=None, help="legacy single-file output (v2 mode)")
ap.add_argument("--report", default=None); ap.add_argument("--scan", action="store_true", help="also write fvb_scan_bNN_candidates.jsonl (OFF by default: scan cuts stopped 12/1 by Fable 2)"); ap.add_argument("--scan_only", help="batch id: only write fvb_scan_<id>_candidates.jsonl (all current data), no normal batch"); ap.add_argument("--include_shape", action="store_true", help="keep shape cuts (default: phys only, Fable 2 ruling after pilot 2)"); a = ap.parse_args()
def parse(t): return [tuple(map(int, m.groups())) for l in t.strip().splitlines() if (m := re.match(r"(\d+)x(\d+) \((-?\d+),(-?\d+),(-?\d+)\)", l.strip()))]
def cells(b): return {(b[2] + i, b[3] + j) for i in range(b[0]) for j in range(b[1])}
def grounded(bs):   # copy of edit_pairs.grounded (stud overlap with adjacent layers from z=0)
    byz = collections.defaultdict(list)
    for i, b in enumerate(bs): byz[b[4]].append(i)
    C = [cells(b) for b in bs]; seen = set(byz.get(0, [])); st = list(seen)
    while st:
        i = st.pop()
        for zz in (bs[i][4] - 1, bs[i][4] + 1):
            for j in byz.get(zz, []):
                if j not in seen and C[i] & C[j]: seen.add(j); st.append(j)
    return len(seen) == len(bs)
def shape(b):
    z0 = min(t[4] for t in b); H = max(t[4] for t in b) - z0 + 1; cl = [set() for _ in range(H)]
    for t in b: cl[t[4] - z0] |= cells(t)
    area = np.array([len(c) for c in cl]); al = set().union(*cl)
    X = max(c[0] for c in al) - min(c[0] for c in al) + 1; Y = max(c[1] for c in al) - min(c[1] for c in al) + 1
    top = next((z for z in range(1, H) if area[z] >= 2 * area[z - 1] and area[z] >= 0.4 * area.max()), None)
    return dict(H=H, foot=X * Y, aspect=H / math.sqrt(X * Y), top_z=top, leg_frac=None if top is None else top / H, z0=z0)
pri = json.load(open(O + "priors.json")); LF, AS = pri["leg_frac"], pri["aspect"]
leak = set(open(B + "notes/speedup_review/pool_leak_drop_prefix_ids.txt").read().split())
pilot = {(r["source_sample"], r["type"]) for r in map(json.loads, open(O + "fvb_pilot_pool.jsonl"))}
pilot_caps = set()   # whole captions used by pilot 1 + pilot 2 (any fvb_pilot*_pool / fvb_pilot2_*.jsonl) are excluded from the refresh
for f in [O + "fvb_pilot_pool.jsonl"] + sorted(glob.glob(O + "fvb_pilot2_*.jsonl")):
    for l in open(f):
        if l.strip(): pilot_caps.add(json.loads(l)["source_prefix_id"])
prev = sorted(glob.glob(O + "fvb_full_b[0-9][0-9]_chairs.jsonl") + glob.glob(O + "fvb_full_b[0-9][0-9]_tables.jsonl")); prev_scan = set()
for f in glob.glob(O + "fvb_scan_b[0-9][0-9]_candidates.jsonl"):
    for l in open(f):
        if l.strip(): prev_scan.add(json.loads(l)["sample_id"])
prev_cuts = set(); prev_caps = set()
for f in prev:
    for l in open(f):
        if l.strip(): x = json.loads(l); prev_cuts.add((x["source_sample"], x["type"])); prev_caps.add(x["source_prefix_id"])
bn = max([int(re.search(r"_b(\d\d)_", f).group(1)) for f in prev] + [int(re.search(r"_b(\d\d)_", f).group(1)) for f in glob.glob(O + "fvb_scan_b[0-9][0-9]_candidates.jsonl")] + [0]) + 1; bid = a.scan_only or f"b{bn:02d}"
# ---- samples
sd = a.samples_dir
if not sd:
    import boto3; s3 = boto3.client("s3"); bk = os.environ["BRICKGPT_BUCKET"]; sd = tempfile.mkdtemp(prefix="h2ep2_")
    for box in ("east", "west"):
        for p in s3.get_paginator("list_objects_v2").paginate(Bucket=bk, Prefix=f"{box}/fs/home/ubuntu/brickgpt-project/harvest2/h2ep2/"):
            for o in p.get("Contents", []):
                if re.search(r"samples_[^/]*\.jsonl$", o["Key"]): s3.download_file(bk, o["Key"], f"{sd}/{box}_{os.path.basename(o['Key'])}")
S = {}
for f in sorted(glob.glob(sd + "/*.jsonl")):
    for l in open(f):
        if l.strip(): r = json.loads(l); S[r["sample_id"]] = r
pool = {}
for l in open(B + "harvest2/pool_new_captions.jsonl"):
    d = json.loads(l); pool[d["prefix_id"]] = d
st = collections.Counter(); cuts = []
for sid, r in sorted(S.items()):
    st["samples"] += 1
    if r["stop_reason"] != "eos": st["not_eos"] += 1; continue
    if r["prefix_id"] in leak: st["leak"] += 1; continue
    if r["prefix_id"] in pilot_caps: st["pilot_caption"] += 1; continue
    if int(r["prefix_len"]) != 0 or r["prefix_id"] not in pool: st["bad_prefix"] += 1; continue
    d = pool[r["prefix_id"]]; L = [l for l in r["continuation_txt"].strip().splitlines() if l.strip()]; bs = parse(r["continuation_txt"])
    if not bs or len(L) != len(bs): st["parse"] += 1; continue
    N = len(bs); j = int(r["j"])
    def add(typ, kind, tag, n, **kw):
        if (sid, typ) in pilot: st["pilot_dup_" + typ] += 1; return
        if (sid, typ) in prev_cuts: st["earlier_batch_dup_" + typ] += 1; return
        if typ == "shape" and not a.include_shape: st["shape_dropped_phys_only"] += 1; return
        cuts.append(dict(src="fvb_full_v1", source_prefix_id=r["prefix_id"], j=j, type=typ, cut_kind=kind, tag=tag, caption=r["caption"], category=d["category"], uid=d["uid"],
                         prefix_txt="\n".join(L[:n]) + "\n", prefix_len=n, gt_n=int(d["gt_n"]), gt_height=int(d["gt_height"]), gt_bricks=d["gt_bricks"], source_sample=sid,
                         source_stop="eos", source_stable=bool(r["stable_strict"]), n_source_bricks=N, cut_frac=round(n / N, 4), near_scratch=bool(n < 5 or n < 0.1 * N), **kw))
    # phys
    if not r["stable_strict"] and r["first_flagged_idx_strict"] is not None:
        f = int(r["first_flagged_idx_strict"]); k = min(f, N)
        if f < 1: st["phys_flag_idx0_empty_prefix"] += 1
        while k >= 1 and f >= 1 and not grounded(bs[:k]): k -= 1
        while False and k >= 1 and not grounded(bs[:k]): k -= 1
        if k < 1:
            if f >= 1: st["phys_no_grounded_prefix"] += 1
        else:
            if k < f: st["phys_walked_back"] += 1
            add("phys", "first_unstable", "phys", k, cut_method="flagged", first_flagged_idx=f, walked_back=int(f - k), needs_gurobi_prefix_check=True)
    # shape (tables)
    if d["category"] == "04379243":
        sh = shape(bs); lf = sh["leg_frac"]; kinds = []
        if lf is not None and lf < LF["P10"]: kinds.append("leg_short")
        if lf is not None and lf > LF["P90"]: kinds.append("leg_long")
        if sh["aspect"] < AS["P10"]: kinds.append("flat")
        if sh["aspect"] > AS["P90"]: kinds.append("tall")
        zs = [t[4] for t in bs]
        def at(layer):   # layer-ordered prefix up to (excluding) layer index
            tgt = layer + sh["z0"]; n = next((i for i, v in enumerate(zs) if v >= tgt), None)
            return n if n and n >= 1 and not any(v < tgt for v in zs[n:]) else None
        if not kinds: continue
        if "tall" in kinds:
            hc = int(round(AS["P25"] * math.sqrt(sh["foot"])))
            n = at(hc) if 1 <= hc < sh["H"] else None
            if n: add("shape", "tall", "tall", n, viol=kinds, cut_layer=hc)
            else: st["shape_tall_nocut"] += 1
        elif sh["top_z"] is not None and sh["top_z"] >= 2:
            for kind, cz in (("leg_top", sh["top_z"]), ("mid_leg", max(1, sh["top_z"] // 2))):
                n = at(cz)
                if n: add("shape", kind, kind.replace("_", ""), n, viol=kinds, cut_layer=cz)
                else: st["shape_nocut"] += 1
        else: st["shape_notop_or_lowtop"] += 1

# ---- scan candidates: idx-0 builds unstable at BOTH tol0 and 1e-6 (need prefix scan), non-pilot, non-leak, eos
SC = []; idx0 = collections.Counter()
for sid, r in sorted(S.items()):
    d = pool.get(r["prefix_id"])
    if d is None or r["stop_reason"] != "eos" or r["prefix_id"] in leak or r["prefix_id"] in pilot_caps or int(r["prefix_len"]) != 0: continue
    if r["stable_strict"] or r["first_flagged_idx_strict"] is None or int(r["first_flagged_idx_strict"]) != 0: continue
    cn = "chair" if d["category"] == "03001627" else "table"
    if r["stable_tol"]: idx0[cn + "_idx0_stable_at_1e-6(excluded)"] += 1; continue
    idx0[cn + "_idx0_unstable_both_tols"] += 1
    if sid in prev_scan: idx0["already_in_earlier_scan_file"] += 1; continue
    bs = parse(r["continuation_txt"])
    SC.append(dict(sample_id=sid, prefix_id=r["prefix_id"], source_prefix_id=r["prefix_id"], j=int(r["j"]), caption=r["caption"], category=d["category"], uid=d["uid"], n_bricks=len(bs),
                   build_txt=r["continuation_txt"], gt_n=int(d["gt_n"]), gt_height=int(d["gt_height"]), cut_method="scan_candidate", batch=bid))
if SC and (a.scan or a.scan_only): open(O + f"fvb_scan_{bid}_candidates.jsonl", "w").write("\n".join(json.dumps(c) for c in SC) + "\n")
print("scan candidates", bid, len(SC), dict(idx0))
if a.scan_only: raise SystemExit
# dedupe + ids
seen = set(); out = []
for c in sorted(cuts, key=lambda c: (c["type"], c["source_sample"], c["cut_kind"])):
    key = (c["uid"], c["prefix_txt"])
    if key in seen: st["dup_prefix"] += 1; continue
    seen.add(key); c["cut_id"] = f"{c['source_prefix_id']}:{c['source_sample']}:{c['cut_kind']}"
    c["prefix_id"] = f"{c['source_prefix_id']}__{c['j']}{c['tag']}"; out.append(c)
for i, c in enumerate(out): c["order"] = i
assert len({c["prefix_id"] for c in out}) == len(out)
out_files = {}
if a.out: open(a.out, "w").write("\n".join(json.dumps(c) for c in out) + "\n")
else:
    for nm, cat in (("chairs", "03001627"), ("tables", "04379243")):
        cs = [c for c in out if c["category"] == cat]; fn = O + f"fvb_full_{bid}_{nm}.jsonl"
        for c in cs: c["batch"] = bid
        if cs: open(fn, "w").write("\n".join(json.dumps(c) for c in cs) + "\n"); out_files[nm] = fn
    a.report = a.report or O + f"fvb_full_{bid}_report"

# ---- funnel for non-pilot samples (counts = samples, caps = distinct captions), per category
FUN = {}
for cname, ccat in (("chair", "03001627"), ("table", "04379243")):
    steps = collections.OrderedDict((k, [0, set()]) for k in ["1_all_samples", "2_eos", "3_not_leak", "4_unstable_strict_with_first_flagged", "5_first_flagged_idx>=1", "6_walkback_found_grounded_prefix", "7_prefix_not_near_scratch(>=5 bricks & >=10%)", "8_not_in_earlier_batch", "9_final_phys_cuts"])
    wb_nothing = wb_back = wb_back_scratch = 0
    for sid, r in S.items():
        d = pool.get(r["prefix_id"])
        if d is None or d["category"] != ccat or r["prefix_id"] in pilot_caps: continue
        def hit(k): steps[k][0] += 1; steps[k][1].add(r["prefix_id"])
        hit("1_all_samples")
        if r["stop_reason"] != "eos": continue
        hit("2_eos")
        if r["prefix_id"] in leak: continue
        hit("3_not_leak")
        if r["stable_strict"] or r["first_flagged_idx_strict"] is None: continue
        hit("4_unstable_strict_with_first_flagged")
        f = int(r["first_flagged_idx_strict"])
        if f < 1: continue
        hit("5_first_flagged_idx>=1")
        bs = parse(r["continuation_txt"]); N = len(bs); k = min(f, N)
        while k >= 1 and not grounded(bs[:k]): k -= 1
        if k < 1: wb_nothing += 1; continue
        hit("6_walkback_found_grounded_prefix")
        if k < f: wb_back += 1
        if k < 5 or k < 0.1 * N:
            if k < f: wb_back_scratch += 1
            continue
        hit("7_prefix_not_near_scratch(>=5 bricks & >=10%)")
        if (sid, "phys") in prev_cuts or (sid, "phys") in pilot: continue
        hit("8_not_in_earlier_batch")
    FUN[cname] = {k: {"samples": v[0], "captions": len(v[1])} for k, v in steps.items()}
    FUN[cname]["walked_back_samples"] = wb_back; FUN[cname]["walked_back_to_near_scratch"] = wb_back_scratch; FUN[cname]["walked_back_to_nothing"] = wb_nothing
    FUN[cname]["9_final_phys_cuts"] = {"samples": sum(1 for c in out if c["category"] == ccat and c["type"] == "phys"), "captions": len({c["source_prefix_id"] for c in out if c["category"] == ccat and c["type"] == "phys"})}
    FUN[cname]["note"] = "step 7 excludes near-scratch for funnel only; the pool keeps near-scratch cuts tagged (final cuts = step 8 + near-scratch ones)"
# ---- report
q = lambda v: {p: round(float(np.percentile(v, p)), 3) for p in (10, 25, 50, 75, 90)} if v else None
R = {"batch": bid if not a.out else "legacy", "files": out_files, "cumulative_distinct_captions_all_batches": len(prev_caps | {c["source_prefix_id"] for c in out}), "cuts_per_eos_build": round(len(out) / max(1, sum(1 for r in S.values() if r["stop_reason"] == "eos")), 3), "funnel_non_pilot": FUN, "scan_candidates": {"batch": bid, "new_rows": len(SC), "counts": dict(idx0)}, "samples_read": len(S), "drops": dict(st), "total_cuts": len(out), "distinct_captions": len({c["source_prefix_id"] for c in out}), "by_type_category": {}, "by_kind": {}, "cut_frac": {}, "near_scratch": {}}
for key, f in (("by_type_category", lambda c: f"{c['type']}|{c['category']}"), ("by_kind", lambda c: c["cut_kind"])):
    for k in sorted({f(c) for c in out}):
        cs = [c for c in out if f(c) == k]; R[key][k] = {"cuts": len(cs), "distinct_captions": len({c["source_prefix_id"] for c in cs})}
for k in sorted({c["cut_kind"] for c in out}) + ["ALL"]:
    cs = [c for c in out if k == "ALL" or c["cut_kind"] == k]
    if not cs: continue
    R["cut_frac"][k] = q([c["cut_frac"] for c in cs]); R["near_scratch"][k] = {"n": sum(c["near_scratch"] for c in cs), "share": round(sum(c["near_scratch"] for c in cs) / max(1, len(cs)), 3)}
R["phys_walked_back_share"] = round(sum(c.get("walked_back", 0) > 0 for c in out if c["type"] == "phys") / max(1, sum(c["type"] == "phys" for c in out)), 3)
json.dump(R, open(a.report + ".json", "w"), indent=1); print(json.dumps(R, indent=1))
