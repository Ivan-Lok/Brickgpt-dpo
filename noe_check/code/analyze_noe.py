"""noE vs ep2 paired analysis on new captions (AI-generated, Claude, 2026-12-01).
python analyze_noe.py <dsg.jsonl> [dsg_seed1.jsonl]"""
import json, glob, sys, os, re, random, collections
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pat = re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
def load(arm):
    d = {}
    for f in sorted(glob.glob(f"{R}/gens/{arm}/*.jsonl")):
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            d.setdefault(r["sample_id"], r)
    return d
def height(txt): return max([int(m.group(5)) for m in pat.finditer(txt)] or [-1]) + 1
def dsg(path):
    D = collections.defaultdict(dict)
    if path and os.path.exists(path):
        for r in map(json.loads, open(path)):
            if r["parse_ok"]: D[r["arm"]][r["object_id"]] = r
    return D
def boot(x, B=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = rng.choice(x, (B, len(x))).mean(1)
    # sign-flip permutation p (paired, two-sided)
    s = rng.choice([-1, 1], (B, len(x))) * x
    p = (np.abs(s.mean(1)) >= abs(x.mean()) - 1e-12).mean()
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), p
def main():
    J = dsg(sys.argv[1]); J1 = dsg(sys.argv[2] if len(sys.argv) > 2 else None)
    Q = {x["object_id"]: x for x in json.load(open(f"{R}/questions_r1.json"))}
    for extra in glob.glob(f"{R}/questions_r*.json"):
        Q.update({x["object_id"]: x for x in json.load(open(extra))})
    A = {a: load(a) for a in ("ep2", "noe")}
    # captions with both samples j=0,1 in both arms (and DSG for all four when DSG requested)
    def ok(a, p, j): return f"{p}_{j}" in A[a]
    caps = sorted(p for p in Q if all(ok(a, p, j) for a in A for j in (0, 1)))
    out = {"n_captions": len(caps)}
    per = collections.defaultdict(dict)  # metric -> arm -> [per-caption mean]
    seedwise = collections.defaultdict(lambda: collections.defaultdict(list))
    same_cont = 0
    gtD = J.get("gt", {})
    for p in caps:
        for a in A:
            vals = collections.defaultdict(list)
            for j in (0, 1):
                r = A[a][f"{p}_{j}"]; sid = f"{p}_{j}"
                st = bool(r["eos"]) and bool(r["stable_strict"])
                h = height(r["continuation_txt"])
                m = dict(stable1=st, eos=bool(r["eos"]), n_bricks=r["n_bricks"], brick_ratio=r["n_bricks"] / r["gt_n"],
                         height=h, height_ratio=h / r["gt_height"], early_stop=r["stop_reason"] != "eos")
                if r["eos"]: m.update(brick_ratio_eos=r["n_bricks"] / r["gt_n"], height_ratio_eos=h / r["gt_height"])
                d = J.get(a, {}).get(sid)
                if d:
                    m.update(dsg=d["score"], q1=bool(d["passed"].get("Q1")))
                    if d["passed"].get("Q1"): m["dsg_given_q1"] = d["score"]
                    if st: m["dsg_stable"] = d["score"]
                    if st and d["score"] >= .8: m["good"] = 1.0
                    else: m["good"] = 0.0
                    d1 = J1.get(a, {}).get(sid)
                    if d1: m["dsg_judge2"] = d1["score"]
                for k, v in m.items():
                    vals[k].append(float(v)); seedwise[k][(a, j)].append(float(v))
            for k, v in vals.items(): per[k].setdefault(a, {})[p] = np.mean(v)
        same_cont += sum(A["ep2"][f"{p}_{j}"]["continuation_txt"] == A["noe"][f"{p}_{j}"]["continuation_txt"] for j in (0, 1))
    out["identical_samples_same_seed"] = same_cont
    rows = []
    for k in ["stable1", "eos", "early_stop", "dsg", "dsg_judge2", "q1", "dsg_given_q1", "dsg_stable", "good",
              "n_bricks", "brick_ratio", "brick_ratio_eos", "height", "height_ratio", "height_ratio_eos"]:
        if k not in per or "noe" not in per[k] or "ep2" not in per[k]: continue
        common = sorted(set(per[k]["ep2"]) & set(per[k]["noe"]))
        e = np.array([per[k]["ep2"][p] for p in common]); n = np.array([per[k]["noe"][p] for p in common])
        m, lo, hi, pv = boot(n - e)
        sw = {f"{a}_j{j}": round(float(np.mean(seedwise[k][(a, j)])), 3) for a in A for j in (0, 1) if seedwise[k][(a, j)]}
        rows.append(dict(metric=k, n=len(common), ep2=round(e.mean(), 3), noe=round(n.mean(), 3), diff=round(m, 3),
                         ci=[round(lo, 3), round(hi, 3)], p=round(pv, 4), seedwise=sw))
    out["rows"] = rows
    # per-question-type pass rates (DSG), arm-level
    qt = collections.defaultdict(lambda: collections.defaultdict(list))
    for a in A:
        for p in caps:
            for j in (0, 1):
                d = J.get(a, {}).get(f"{p}_{j}")
                if not d: continue
                for q in Q[p]["questions"]: qt[q.get("type", "?")][a].append(float(bool(d["passed"].get(q["id"]))))
    for p in caps:
        d = gtD.get(p)
        if d:
            for q in Q[p]["questions"]: qt[q.get("type", "?")]["gt"].append(float(bool(d["passed"].get(q["id"]))))
    out["qtype_pass"] = {t: {a: (round(np.mean(v), 3), len(v)) for a, v in arms.items()} for t, arms in qt.items()}
    if gtD: out["gt_dsg"] = round(np.mean([gtD[p]["score"] for p in caps if p in gtD]), 3)
    # judge test-retest on same builds
    if J1:
        tr = [abs(J[a][s]["score"] - J1[a][s]["score"]) for a in A for s in J1.get(a, {}) if s in J.get(a, {})]
        out["judge_retest_mean_abs_diff_per_build"] = round(float(np.mean(tr)), 3) if tr else None
    # category split
    cat = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in caps:
        c = "table" if Q[p].get("category") == "04379243" else "chair"
        for k in ("stable1", "dsg"):
            if p in per.get(k, {}).get("noe", {}) and p in per[k]["ep2"]:
                cat[c][k].append(per[k]["noe"][p] - per[k]["ep2"][p])
    out["by_category_diff"] = {c: {k: (round(np.mean(v), 3), len(v)) for k, v in d.items()} for c, d in cat.items()}
    print(json.dumps(out, indent=1))
main()
