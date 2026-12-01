"""Paired DSG comparison of a new dev131 arm vs ep2 (AI-generated, Claude, 2026-12-01).
python3 eval_arm_vs_ep2.py <arm> <per_sample_csv_arm> <per_sample_csv_ep2> <ds_arm.jsonl> <gem_arm.jsonl> [<other_arm> <other_ds.jsonl> <other_gem.jsonl> <other_csv>]  (optional extra paired table arm vs other_arm)
ep2 rows = arm 'prefix' in results/full_both_s0.jsonl (DeepSeek) and results/gemini/full_both_medium_s0.jsonl (Gemini)."""
import json, sys, csv, random, statistics as st, collections
arm, ca, ce, dsf, gmf = sys.argv[1:6]; other = sys.argv[6:10]
def load(f, a): return {r["object_id"]: r for r in map(json.loads, open(f)) if r["arm"] == a and r["parse_ok"]}
D = {"DeepSeek": (load(dsf, arm), load("results/full_both_s0.jsonl", "prefix")), "Gemini": (load(gmf, arm), load("results/gemini/full_both_medium_s0.jsonl", "prefix"))}
rd = lambda f: {r["object_id"]: r for r in csv.DictReader(open(f))}
CA, CE = rd(ca), rd(ce); cat = {k: v["category"] for k, v in CA.items()}
def boot(d, n=5000):
    rnd = random.Random(0); m = sorted(st.mean(rnd.choices(d, k=len(d))) for _ in range(n)); return m[int(.025 * n)], m[int(.975 * n)]
out = [f"# {arm} vs ep2 (dev131, paired; DSG variant both, same prompts/questions as stored arms)\n", "| subset | judge | n | DSG ep2 | DSG " + arm + " | diff [95% bootstrap CI] | Q1 pass ep2 | Q1 pass new |", "|---|---|---|---|---|---|---|---|"]
for sub in ["all", "chairs", "tables"]:
    for j, (A, E) in D.items():
        ids = [i for i in A if i in E and (sub == "all" or cat.get(i) == sub)]
        d = [A[i]["score"] - E[i]["score"] for i in ids]; lo, hi = boot(d)
        q = lambda X: st.mean(X[i]["passed"].get("Q1", False) for i in ids)
        out.append(f"| {sub} | {j} | {len(ids)} | {st.mean(E[i]['score'] for i in ids):.3f} | {st.mean(A[i]['score'] for i in ids):.3f} | {st.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] | {q(E):.3f} | {q(A):.3f} |")
out += ["", "| subset | solid-box (dense flag) ep2 | new | solid80 (fill>=.8) ep2 | new | n |", "|---|---|---|---|---|---|"]
for sub in ["all", "chairs", "tables"]:
    ids = [i for i in CA if i in CE and (sub == "all" or cat[i] == sub)]
    f = lambda C, k: st.mean((C[i][k] == "True") if k == "dense" else float(C[i]["fill"]) >= .8 for i in ids)
    out.append(f"| {sub} | {f(CE,'dense'):.3f} | {f(CA,'dense'):.3f} | {f(CE,'x'):.3f} | {f(CA,'x'):.3f} | {len(ids)} |")
if other:
    oarm, ods, ogm, ocsv = other; OD = {"DeepSeek": (D["DeepSeek"][0], load(ods, oarm)), "Gemini": (D["Gemini"][0], load(ogm, oarm))}; CO = rd(ocsv)
    out += ["", f"# {arm} vs {oarm} (paired)", "", "| subset | judge | n | DSG " + oarm + " | DSG " + arm + " | diff [95% CI] | Q1 " + oarm + " | Q1 " + arm + " |", "|---|---|---|---|---|---|---|---|"]
    for sub in ["all", "chairs", "tables"]:
        for j, (A, E) in OD.items():
            ids = [i for i in A if i in E and (sub == "all" or cat.get(i) == sub)]
            d = [A[i]["score"] - E[i]["score"] for i in ids]; lo, hi = boot(d)
            q = lambda X: st.mean(X[i]["passed"].get("Q1", False) for i in ids)
            out.append(f"| {sub} | {j} | {len(ids)} | {st.mean(E[i]['score'] for i in ids):.3f} | {st.mean(A[i]['score'] for i in ids):.3f} | {st.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] | {q(E):.3f} | {q(A):.3f} |")
    ids = [i for i in CA if i in CO]; out += ["", f"dense flag: {oarm} {st.mean(CO[i]['dense']=='True' for i in ids):.3f} vs {arm} {st.mean(CA[i]['dense']=='True' for i in ids):.3f}"]
ps = lambda f: sum(r["parse_ok"] for r in map(json.loads, open(f)))
out += ["", f"parse_ok: DS new {len(D['DeepSeek'][0])}/131, Gemini new {len(D['Gemini'][0])}/131. Gemini cumulative spend in dsg/results/gemini_spend_ledger.jsonl."]
open(f"results/{arm}_vs_ep2.md", "w").write("\n".join(out)); print("\n".join(out))
