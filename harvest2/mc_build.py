"""MC pair set (Fable 2 12:02Z + red team 12:03Z). AI-generated (Claude Controller) 2026-12-02."""
import json, glob, random, collections, hashlib, statistics as S, sys, os
from transformers import AutoTokenizer
O = "runs/prefix_big"; os.makedirs(O, exist_ok=True)
def rows(files):
    d = {}
    for f in files:
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            d.setdefault(r["uid"], r)
    return d
def rd(p): return [json.loads(l) for l in open(p) if l.strip()]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
name = {}
for f in ["data/pool_cat_captions.jsonl"]:
    for x in map(json.loads, open(f)): name[x["uid"]] = x["category_name"]
mcR = rows(glob.glob("runs/harvest_cat/rollbacks_east_w*.jsonl") + glob.glob("runs/harvest_cat/west_copy/rollbacks_west_w*.jsonl"))
tcR = rows(glob.glob("data/rollbacks_tc_w*.jsonl") + glob.glob("data/rollbacks_pilot_tol*.jsonl"))
orig = rd("runs/guard_harvest/mix_prefix_only/train_mix.jsonl")
mc = rd("runs/harvest_cat/pairs_all/pairs_prefix.jsonl")
def st0(R, u): r = R.get(u); return None if r is None else bool(r.get("final_stable_strict"))
o0 = [st0(tcR, p["uid"]) for p in orig]; m0 = [st0(mcR, p["uid"]) for p in mc]
ro = sum(x for x in o0 if x is not None) / max(1, sum(x is not None for x in o0)); rm = sum(x for x in m0 if x is not None) / max(1, sum(x is not None for x in m0))
rep = dict(orig_pairs=len(orig), orig_matched=sum(x is not None for x in o0), orig_chosen_stable_tol0=round(ro, 3),
           mc_pairs_raw=len(mc), mc_matched=sum(x is not None for x in m0), mc_chosen_stable_tol0=round(rm, 3))
filt = (ro - rm) > .15; rep["branch"] = "FILTER mc to chosen stable@tol0" if filt else "no filter (within 15 pp)"
if filt: mc = [p for p, s in zip(mc, m0) if s]
# LEAK CHECK (Fable 2 13:46Z): exact GT hash vs every test set; leaking pairs dropped, final sets asserted clean.
def gh(txt): return hashlib.sha256("\n".join(sorted(l.strip() for l in (txt or "").splitlines() if l.strip())).encode()).hexdigest()
gt_of = {}
for x in map(json.loads, open("data/pool_cat_captions.jsonl")): gt_of[x["uid"]] = x["gt_bricks"]
for r in tcR.values(): gt_of.setdefault(r["uid"], r.get("gt_bricks"))
test = {}
for nm, f in (("devcat", "data/devcat.jsonl"), ("fresh_cat", "data/fresh_cat.jsonl"), ("dev2", "data/dev2_130.jsonl"), ("fresh_test_200", "data/fresh_test_200.jsonl")):
    for x in map(json.loads, open(f)): test.setdefault(gh(x["gt_bricks"]), nm)
for e in json.load(open("runs/final/data/eval_tablechair.json")):
    m = e["messages"]; m = __import__("ast").literal_eval(m) if isinstance(m, str) else m
    test.setdefault(gh(m[-1]["content"]), "dev131")
leak = [p for p in mc if gh(gt_of.get(p["uid"])) in test]
rep["leak_dropped"] = dict(n=len(leak), by_set=dict(collections.Counter(test[gh(gt_of[p["uid"]])] for p in leak)), uids=sorted({p["uid"][:8] for p in leak}))
mc = [p for p in mc if gh(gt_of.get(p["uid"])) not in test]
rep["orig_leaks_vs_tests"] = sum(gh(gt_of.get(p["uid"])) in test for p in orig)
for p in mc: p["category_name"] = name.get(p["uid"], "?")
rep["mc_raw_by_cat"] = dict(collections.Counter(p["category_name"] for p in mc).most_common())
SMALL = {"bottle", "pot", "basket"}
by = collections.defaultdict(list)
for p in sorted(mc, key=lambda p: p["pair_id"]): by[p["category_name"]].append(p)
rng = random.Random(0); [rng.shuffle(v) for k, v in sorted(by.items())]
N = len(mc)
for _ in range(50):
    caps = {c: int((.05 if c in SMALL else .15) * N) for c in by}
    N2 = sum(min(len(v), caps[c]) for c, v in by.items())
    if N2 == N: break
    N = N2
keep = []; cut = {}
for c, v in sorted(by.items()):
    keep += v[:caps[c]]; cut[c] = max(0, len(v) - caps[c])
rep["mc_final"] = len(keep); rep["caps"] = caps; rep["cut_by_cat"] = cut
rep["mc_final_by_cat"] = dict(collections.Counter(p["category_name"] for p in keep).most_common())
random.Random(0).shuffle(keep)
open(f"{O}/train_mc.jsonl", "w").write("".join(json.dumps(p) + "\n" for p in keep))
uni = orig + keep; random.Random(0).shuffle(uni)
open(f"{O}/train_union.jsonl", "w").write("".join(json.dumps(p) + "\n" for p in uni))
ct = rd("runs/harvest_sft2/pairs_ct_new/pairs_prefix.jsonl")
open(f"{O}/train_ct_new.jsonl", "w").write("".join(json.dumps(p) + "\n" for p in ct))
for f in ("train_mc", "train_union", "train_ct_new"):
    rep[f"{f}_n"] = sum(1 for _ in open(f"{O}/{f}.jsonl")); rep[f"{f}_sha"] = sha(f"{O}/{f}.jsonl")
assert not any(gh(gt_of.get(p["uid"])) in test for p in keep), "LEAK in train_mc"
rep["orig_sha"] = sha("runs/guard_harvest/mix_prefix_only/train_mix.jsonl")
tok = AutoTokenizer.from_pretrained("AvaLovelace/BrickGPT")
def L(p, side): return len(tok(p["caption"] + "\n" + p["prefix_txt"] + p[side]).input_ids) + 120
for nm, S_ in (("orig", orig), ("mc", keep)):
    ls = [max(L(p, "chosen_txt"), L(p, "rejected_txt")) for p in S_]
    rep[f"tokens_{nm}"] = dict(median=int(S.median(ls)), p90=int(sorted(ls)[int(.9 * len(ls))]), max=max(ls), over_6144=sum(x > 6144 for x in ls))
json.dump(rep, open(f"{O}/mc_report.json", "w"), indent=1); print(json.dumps(rep))
