# SFT2 harvest caption pool (Fable 2 H4 22:06Z). AI-generated (Claude Controller) 2026-12-01.
# pool_new_captions minus: leak prefix_ids, captions/objects already in h2ep2 samples (both boxes), fresh_test_200, eval_dataset,
# eval_tablechair (dev131), dev2_130, harvest_tc + pilot captions. Exclusion by uid/object_id AND exact caption text.
# Then one caption per uid (rollback_logger dedupes on uid), seeded shuffle 20261201, halves -> East (first) / West (second).
import json, glob, random, hashlib, collections, sys
def rows(p):
    t = open(p).read().strip()
    if t.startswith("["): return json.loads(t)
    return [json.loads(l) for l in t.splitlines() if l.strip()]
def ids(r): return {str(r[k])[:31] for k in ("uid", "object_id") if k in r and r[k]}
pool = rows("data/pool_new_captions.jsonl"); print("pool", len(pool))
leak = {l.strip() for l in open(sys.argv[1]) if l.strip()}
ex_ids, ex_cap, ex_pid, why = set(), set(), set(), collections.Counter()
for p in glob.glob("harvest2/h2ep2/samples_*_w*.jsonl") + glob.glob("harvest2/h2ep2_west/samples_*_w*.jsonl"):
    if p.endswith(".json"): continue
    for r in rows(p):
        ex_pid.add(r.get("prefix_id")); ex_ids |= ids(r)
        if r.get("caption"): ex_cap.add(r["caption"].strip())
print("h2ep2 prefix_ids", len(ex_pid))
for p in ["data/fresh_test_200.jsonl", "data/eval_dataset.json", "runs/final/data/eval_tablechair.json", "data/dev2_130.jsonl", "data/dev2_130_eval.json",
          "data/captions_tablechair.jsonl", "data/captions_pilot.jsonl"]:
    for r in rows(p):
        ex_ids |= ids(r); c = r.get("caption")
        if c: ex_cap.add(c.strip())
keep, seen = [], set()
for r in pool:
    if r["prefix_id"] in leak: why["leak"] += 1; continue
    if r["prefix_id"] in ex_pid: why["h2ep2_prefix"] += 1; continue
    if ids(r) & ex_ids: why["uid_excluded"] += 1; continue
    if r["caption"].strip() in ex_cap: why["caption_excluded"] += 1; continue
    if r["uid"] in seen: why["dup_uid"] += 1; continue
    seen.add(r["uid"]); keep.append(r)
random.Random(20261201).shuffle(keep)
h = len(keep) // 2; parts = {"east": keep[:h], "west": keep[h:]}
for b, P in parts.items():
    with open(f"data/captions_sft2_{b}.jsonl", "w") as f:
        for r in P: f.write(json.dumps(r) + "\n")
cat = lambda P: dict(collections.Counter({"03001627": "chair", "04379243": "table"}.get(r["category"], r["category"]) for r in P))
rep = dict(pool=len(pool), dropped=dict(why), kept=len(keep), mix=cat(keep), east=len(parts["east"]), west=len(parts["west"]), mix_east=cat(parts["east"]), mix_west=cat(parts["west"]),
           sha={b: hashlib.sha256(open(f"data/captions_sft2_{b}.jsonl", "rb").read()).hexdigest() for b in parts})
json.dump(rep, open("data/captions_sft2_report.json", "w"), indent=1); print(json.dumps(rep))
