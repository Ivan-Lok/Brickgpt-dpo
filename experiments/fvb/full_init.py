import sys, json, os; sys.argv = ["x", "."]
src = open("code/pilot2.py").read().split('if __name__')[0].replace('if pclass(pid) == "near-scratch": continue\n        cs = cands(pid); cat = p["category"]', 'cs = cands(pid); cat = p["category"]')
exec(src)
OUTF = B + "notes/fvb_full/"; os.makedirs(OUTF, exist_ok=True)
def rows(pr, batch):
    L = []
    for i, (pid, a, b) in enumerate(pr):
        p = P[pid]
        L.append(dict(pair_id=f"fvbfull_{batch}_{pid}_{i}", batch=batch, uid=p["uid"], variant="prefix", pair_kind="FVBv2_phys", caption=p["caption"], prefix_txt=p["prefix_txt"], chosen_txt=a["suffix_txt"], rejected_txt=b["suffix_txt"], chosen_eos=a["eos"], rejected_eos=b["eos"], n_w=a["n_suffix"], n_l=b["n_suffix"], prefix_len=p["prefix_len"], sample_id=a["sid"], rejected_sample_id=b["sid"], model="runs/final/models/prefix", cut_id=p["cut_id"], category=p["category"], cut_type=p["type"], prefix_class=pclass(pid), near_scratch=pclass(pid) == "near-scratch", rejected_truncated=bool(b["trunc"]), rejected_stop=b["stop"], d_chosen=a["d"], d_rejected=b["d"], chosen_dsg_score=a["dsg_score"], brick_ratio_full=round(a["n_full"] / b["n_full"], 3), H_w=a["H"], H_l=b["H"], n_full_w=a["n_full"], n_full_l=b["n_full"]))
    return L
phys = [x for x in pairs("v2") if P[x[0]]["type"] == "phys"]
floorless = [x for x in pairs("v2", dsg_floor=False) if P[x[0]]["type"] == "phys"]
for fn, pr in (("fvb_phys_pairs.jsonl", phys), ("stab_h2_pairs_all.jsonl", floorless)):
    open(OUTF + fn, "w").write("\n".join(json.dumps(x) for x in rows(pr, "pilot2")) + "\n")
    L = rows(pr, "pilot2"); print(fn, len(L), "near-scratch", sum(l["near_scratch"] for l in L), "captions", len({l["caption"] for l in L}), collections.Counter(cat_name(p) for p, _, _ in pr))
