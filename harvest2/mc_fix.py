# train_mc = pre_leakfix train_mc minus the 10 GT-leak pairs (same caps as before: 72/24), per Fable 2 13:46Z (470/754).
import json, random, hashlib, collections
O = "runs/prefix_big"; rep = json.load(open(f"{O}/mc_report.json"))
leak = set(rep["leak_dropped"]["uids"])
old = [json.loads(l) for l in open(f"{O}/train_mc.jsonl.pre_leakfix")]
keep = [p for p in old if p["uid"][:8] not in leak]
assert len(old) - len(keep) == rep["leak_dropped"]["n"] == 10, (len(old), len(keep))
open(f"{O}/train_mc.jsonl", "w").write("".join(json.dumps(p) + "\n" for p in keep))
orig = [json.loads(l) for l in open("runs/guard_harvest/mix_prefix_only/train_mix.jsonl")]
uni = orig + keep; random.Random(0).shuffle(uni)
open(f"{O}/train_union.jsonl", "w").write("".join(json.dumps(p) + "\n" for p in uni))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
rep.update(note="final = pre_leakfix caps (72/24) minus 10 GT-leak pairs; mc_final/caps fields above are from the re-capped dry run and superseded",
           train_mc_n=len(keep), train_mc_sha=sha(f"{O}/train_mc.jsonl"), train_union_n=len(uni), train_union_sha=sha(f"{O}/train_union.jsonl"),
           mc_final_by_cat=dict(collections.Counter(p["category_name"] for p in keep).most_common()))
json.dump(rep, open(f"{O}/mc_report.json", "w"), indent=1)
print(rep["train_mc_n"], rep["train_mc_sha"], rep["train_union_n"], rep["train_union_sha"], rep["mc_final_by_cat"])
