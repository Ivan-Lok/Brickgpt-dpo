import sys, os, json, random, textwrap
MAXJ = int(sys.argv[1]); MODE = "optimistic"
sys.argv = ["x", "s3", "out", "s3/src"]
exec(open("code/fvb_gate.py").read().split('if __name__')[0])
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
def allpairs(maxj, ratio=True, cap=2):
    out = []
    for pid, p in P.items():
        if pclass(pid) == "near-scratch" or (CHK[pid]["first_flagged_idx_strict"] == 0 and p["type"] == "phys"): continue
        cs = cands(pid, maxj); cat = p["category"]
        ch = [c for c in cs if is_chosen(c, cat, "optimistic")]; rj = [c for c in cs if is_rej(c, cat)]
        el = sorted(((abs(math.log(a["n_full"] / b["n_full"])), a["sid"], b["sid"], a, b) for a in ch for b in rj if a is not b and (not ratio or .8 <= a["n_full"] / b["n_full"] <= 1.25)), key=lambda x: x[:3])
        used = set(); k = 0
        for _, _, _, a, b in el:
            if cap and (a["sid"] in used or b["sid"] in used): continue
            out.append((pid, a, b)); used |= {a["sid"], b["sid"]}; k += 1
            if cap and k == cap: break
    return out
def probe(prs, name):
    res = {"n_pairs": len(prs), "n_cuts": len({p for p, _, _ in prs})}
    if len(prs) < 6: return res | {"note": "too few"}
    g = np.array([hash(p) % 10**6 for p, _, _ in prs])
    feats = {"d_tokens(suffix, proxy)": lambda a, b: a["tok_suffix"] - b["tok_suffix"], "d_bricks(full)": lambda a, b: a["n_full"] - b["n_full"], "d_height": lambda a, b: a["H"] - b["H"]}
    for fn, f in feats.items():
        d = np.array([f(a, b) for _, a, b in prs], float); sd = d.std() or 1
        X = np.concatenate([d, -d])[:, None] / sd; y = np.concatenate([np.ones(len(d)), np.zeros(len(d))]); gg = np.concatenate([g, g])
        k = min(5, len(set(g))); accs = []
        for tr, te in GroupKFold(k).split(X, y, gg):
            m = LogisticRegression(fit_intercept=False).fit(X[tr], y[tr]); accs.append((m.predict(X[te]) == y[te]).mean())
        res[fn] = dict(cv_acc=round(float(np.mean(accs)), 3), frac_chosen_larger=round(float((d > 0).mean()), 3), frac_equal=round(float((d == 0).mean()), 3), mean_delta=round(float(d.mean()), 2))
    return res
if __name__ == "__main__":
    R = {}
    for tag, kw in {"capped2_ratio": dict(), "uncapped_ratio": dict(cap=0), "capped2_NO_ratio_filter": dict(ratio=False)}.items():
        pr = allpairs(MAXJ, **kw); R[tag] = probe(pr, tag)
        R[tag]["by_type"] = dict(collections.Counter(P[p]["type"] + ("/table" if P[p]["category"] == TABLE else "/chair") for p, _, _ in pr))
    print(f"j<{MAXJ}+orig, DSG-pending counted as pass"); print(json.dumps(R, indent=1))
    os.makedirs("pilot_out", exist_ok=True)
    json.dump(R, open(f"pilot_out/shortcut_probe_j{MAXJ}.json", "w"), indent=1)
    # dump pairs (capped2 + ratio) in train format
    pr = allpairs(MAXJ); lines = []
    for i, (pid, a, b) in enumerate(pr):
        p = P[pid]
        lines.append(dict(pair_id=f"fvb_{pid}_{i}", uid=p["uid"], variant="prefix", pair_kind="FVB_" + p["type"], caption=p["caption"], prefix_txt=p["prefix_txt"], chosen_txt=a["suffix_txt"], rejected_txt=b["suffix_txt"],
            chosen_eos=a["eos"], rejected_eos=b["eos"], n_w=a["n_suffix"], n_l=b["n_suffix"], prefix_len=p["prefix_len"], sample_id=a["sid"], rejected_sample_id=b["sid"], model="runs/final/models/prefix",
            cut_id=p["cut_id"], category=p["category"], cut_type=p["type"], prefix_class=pclass(pid), rejected_truncated=b["trunc"], rejected_reason=rej_reason(b, p["category"]), rejected_stop=b["stop"], chosen_source=a["kind"], rejected_source=b["kind"],
            chosen_dsg_score=a["dsg_score"], chosen_dsg_status=("pass" if a["dsg"] else "PENDING" if a["dsg"] is None else "fail"), brick_ratio_full=round(a["n_full"] / b["n_full"], 3), n_full_w=a["n_full"], n_full_l=b["n_full"], H_w=a["H"], H_l=b["H"]))
    open(f"pilot_out/fvb_pilot_pairs_j{MAXJ}.jsonl", "w").write("\n".join(json.dumps(x) for x in lines) + "\n")
    print(len(lines), collections.Counter(l["chosen_dsg_status"] for l in lines), collections.Counter((l["cut_type"], l["category"][-3:], l["rejected_reason"]) for l in lines))
