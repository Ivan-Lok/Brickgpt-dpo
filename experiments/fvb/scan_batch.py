"""Append one fvb_full batch to cumulative pair files (frozen v2 phys rules + tight rejected rule; AI-generated, Claude, 2026-12-01). Usage: python3 -I full_batch.py <scratch> <batch e.g. b01> <wall_box_h>"""
import sys, json, os, glob, collections
SCR, BATCH, WALLH = sys.argv[1], sys.argv[2], float(sys.argv[3])
src = open(SCR + "/code/pilot2.py").read().split('if __name__')[0]
a = src.index("P = {}; CHK = {}; SM"); b = src.index("SRC = {}")
loader = '''P = {}; CHK = {}; SM = collections.defaultdict(list)
for f in glob.glob(f"{SCR}/NOCHECK*"):
    for l in open(f): c = json.loads(l); CHK[c["prefix_id"]] = c
for t in ("chairs", "tables"):
    for f in glob.glob(f"{SCR}/scan/fvb_scan_{BATCH}_{t}/samples_*.jsonl"):
        for l in open(f): s = json.loads(l); SM[s["prefix_id"]].append(s)
    for l in open(N + f"fvb_scan_{BATCH}_{t}.jsonl"):
        p = json.loads(l); p["pool"] = t; p["type"] = "phys"; p["cut_id"] = f"{p['source_prefix_id']}:{p['source_sample']}:scan"; p["cut_kind"] = "scan"
        if p["prefix_id"] in SM:
            P[p["prefix_id"]] = p; CHK.setdefault(p["prefix_id"], dict(stable_tol0=True, floating_idx=[], first_flagged_idx_strict=None))   # no b01 prefix_check file: pool pre-filtered by Controller; assume clean
'''
src = src[:a] + loader + src[b:]
src = src.replace('if pclass(pid) == "near-scratch": continue\n        cs = cands(pid); cat = p["category"]', 'cs = cands(pid); cat = p["category"]')
src = src.replace('WALL_H = 3247 / 3600', 'WALL_H = %f' % WALLH).replace("SCR = sys.argv[1]", "")
sys.argv = sys.argv[:1]
exec(src)
TIGHT = True
OUTF = B + "notes/fvb_full/"
def rows(pr):
    L = []
    for i, (pid, a_, b_) in enumerate(pr):
        p = P[pid]
        L.append(dict(pair_id=f"fvbscan_{BATCH}_{pid}_{i}", batch=BATCH, uid=p["uid"], variant="prefix", pair_kind="FVBv2_phys", caption=p["caption"], prefix_txt=p["prefix_txt"], chosen_txt=a_["suffix_txt"], rejected_txt=b_["suffix_txt"], chosen_eos=a_["eos"], rejected_eos=b_["eos"], n_w=a_["n_suffix"], n_l=b_["n_suffix"], prefix_len=p["prefix_len"], sample_id=a_["sid"], rejected_sample_id=b_["sid"], model="runs/final/models/prefix", cut_id=p["cut_id"], category=p["category"], cut_type=p["type"], cut_method="scan", prefix_class=pclass(pid), near_scratch=pclass(pid) == "near-scratch", rejected_truncated=bool(b_["trunc"]), rejected_stop=b_["stop"], d_chosen=a_["d"], d_rejected=b_["d"], chosen_dsg_score=a_["dsg_score"], brick_ratio_full=round(a_["n_full"] / b_["n_full"], 3), H_w=a_["H"], H_l=b_["H"], n_full_w=a_["n_full"], n_full_l=b_["n_full"], tok_suffix_w=a_["tok_suffix"], tok_suffix_l=b_["tok_suffix"]))
    return L
def cumprobe(L):
    if len(L) < 6: return "n<6"
    g = np.array([hash(l["cut_id"]) % 10**6 for l in L]); res = {}
    for fn, f in {"tok": lambda l: l["tok_suffix_w"] - l["tok_suffix_l"], "bricks": lambda l: l["n_full_w"] - l["n_full_l"], "height": lambda l: l["H_w"] - l["H_l"]}.items():
        d = np.array([f(l) if f(l) is not None else 0 for l in L], float); sd = d.std() or 1
        X = np.concatenate([d, -d])[:, None] / sd; y = np.concatenate([np.ones(len(d)), np.zeros(len(d))]); gg = np.concatenate([g, g]); acc = []
        for tr, te in GroupKFold(min(5, len(set(g)))).split(X, y, gg): acc.append((LogisticRegression(fit_intercept=False).fit(X[tr], y[tr]).predict(X[te]) == y[te]).mean())
        res[fn] = round(float(np.mean(acc)), 2)
    return res
def tokfill(l):   # pilot2 rows lack tok fields -> proxy from texts
    if "tok_suffix_w" not in l: l["tok_suffix_w"] = toks(l["chosen_txt"]); l["tok_suffix_l"] = toks(l["rejected_txt"])
    return l
summary = {}
for fn, kw in (("fvb_scan_pairs.jsonl", dict()), ("stab_h2_scan_pairs.jsonl", dict(dsg_floor=False))):
    pr = [x for x in pairs("v2", **kw) if P[x[0]]["type"] == "phys"]
    new = rows(pr)
    old = [json.loads(l) for l in open(OUTF + fn) if l.strip()] if os.path.exists(OUTF + fn) else []
    old = [x for x in old if x.get("batch") != BATCH]       # idempotent re-run
    allr = old + new
    open(OUTF + fn, "w").write("".join(json.dumps(x) + "\n" for x in allr))
    cumfn = "fvb_phys_pairs.jsonl" if fn == "fvb_scan_pairs.jsonl" else "stab_h2_pairs_all.jsonl"
    cum = [json.loads(l) for l in open(OUTF + cumfn) if l.strip()]
    cum = [x for x in cum if not x["pair_id"].startswith(f"fvbscan_{BATCH}_")] + new
    open(OUTF + cumfn, "w").write("".join(json.dumps(x) + "\n" for x in cum))
    summary[fn + "_MERGED_cum"] = dict(pairs=len(cum), captions=len({x["caption"] for x in cum}), chair_table=[sum(x["category"] != TABLE for x in cum), sum(x["category"] == TABLE for x in cum)], near_scratch_share=round(sum(x["near_scratch"] for x in cum) / len(cum), 3), scan_share=round(sum(x.get("cut_method") == "scan" for x in cum) / len(cum), 3), probe=cumprobe([tokfill(dict(x)) for x in cum]))
    allr = [tokfill(x) for x in allr]
    cn = lambda x: "table" if x["category"] == TABLE else "chair"
    ph_cuts = [pid for pid in P if P[pid]["type"] == "phys"]
    summary[fn] = dict(batch_pairs=len(new), batch_pairs_per_boxh=round(len(new) / WALLH, 1), batch_cuts=len(ph_cuts), batch_cuts_with_pair=len({p for p, _, _ in pr}), batch_chair_table=[sum(cn(x) == "chair" for x in new), sum(cn(x) == "table" for x in new)],
        batch_near_scratch=sum(x["near_scratch"] for x in new), cum_pairs=len(allr), cum_captions=len({x["caption"] for x in allr}), cum_chair_table=[sum(cn(x) == "chair" for x in allr), sum(cn(x) == "table" for x in allr)],
        cum_near_scratch_share=round(sum(x["near_scratch"] for x in allr) / max(1, len(allr)), 3), cum_probe=cumprobe(allr), batch_trunc_rej=sum(x["rejected_truncated"] for x in new))
for fn, kw in (("v2", dict()),):
    pr = [x for x in pairs("v2") if P[x[0]]["type"] == "phys"]
    ex = [pid for pid in P if pclass(pid) != "near-scratch"]
    for cn_ in ("chairs", "tables"):
        cc = [pid for pid in ex if P[pid]["pool"] == cn_]; summary["gate_" + cn_] = f"{len({p for p,_,_ in pr if p in cc})}/{len(cc)} non-near-scratch cuts with pair"
    summary["gate_phys_all_nonscratch"] = f"{len({p for p,_,_ in pr if p in ex})}/{len(ex)} = {len({p for p,_,_ in pr if p in ex})/max(1,len(ex)):.3f}"
    summary["batch_near_end_pairs"] = sum(1 for p, _, _ in pr if P[p].get("near_end"))
    summary["cut_frac_median"] = float(np.median([P[p]["cut_frac"] for p in P]))
print(json.dumps(summary, indent=1))
print("cuts in batch:", collections.Counter((P[p]["pool"], pclass(p)) for p in P), "src missing:", [p["source_sample"] for p in P.values() if p["source_sample"] not in SRC][:3])
