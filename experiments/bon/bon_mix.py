"""Final BoN DPO mix (AI-generated, Claude, 2026-12-01). usage: python bon_mix.py <batch dir> <pairs dir> <out dir> [--kinds S,C,F,L]
keep = judge keep, or escalate with newest reviewer verdict == chosen side. Drops: F with offset/layer/step/tier/uneven
caption; F/C with chosen DINO-vs-GT < rejected. Train/heldout split follows the pairs dir."""
import collections, glob, json, os, re, sys
bd, pd, od = sys.argv[1:4]
kinds = set(sys.argv[sys.argv.index("--kinds") + 1].split(",")) if "--kinds" in sys.argv else None
root = os.path.dirname(bd.rstrip("/"))
ver = {}
for b in sorted(glob.glob(root + "/batch_*")):
    vf, kf = b + "/escalate_verdicts.jsonl", b + "/sheets_escalate/key.json"
    if not (os.path.exists(vf) and os.path.exists(kf)):
        continue
    key = json.load(open(kf))
    for l in open(vf):
        v = json.loads(l); k = key.get(str(v["num"]))
        if not k: continue
        side = {"A": k["A"], "B": "rejected" if k["A"] == "chosen" else "chosen"}.get(v["pick"], "U")
        ver[k["pair_id"]] = side
train_ids = {json.loads(l)["pair_id"] for l in open(pd + "/train_mix.jsonl")}
dec = [json.loads(l) for l in open(bd + "/decided.jsonl")]
FRE = re.compile(r"offset|layer|step|tier|uneven", re.I)
out, why = {"train": [], "heldout": []}, collections.Counter()
for x in dec:
    d = x["judge_decision"]
    if d == "escalate":
        v = ver.get(x["pair_id"])
        if v is None: why["escalate_unreviewed"] += 1; continue
        if v != "chosen": why[f"reviewer_{v}"] += 1; continue
        why["reviewer_chosen"] += 1
    elif d != "keep":
        why[d] += 1; continue
    if kinds and x["pair_kind"] not in kinds: why["kind_filtered"] += 1; continue
    if x["pair_kind"] == "F" and FRE.search(x["caption"]): why["F_caption_rule"] += 1; continue
    if x["pair_kind"] in ("F", "C") and x.get("dino_w") is not None and x.get("dino_l") is not None and x["dino_w"] < x["dino_l"]:
        why["FC_dino_rule"] += 1; continue
    out["train" if x["pair_id"] in train_ids else "heldout"].append(x)
os.makedirs(od, exist_ok=True)
for k, fn in (("train", "train_mix.jsonl"), ("heldout", "heldout_guard.jsonl")):
    with open(f"{od}/{fn}", "w") as f:
        for x in out[k]: f.write(json.dumps(x) + "\n")
s = dict(train=len(out["train"]), heldout=len(out["heldout"]), reasons=why,
         kinds=collections.Counter(x["pair_kind"] for x in out["train"]), verdicts=len(ver))
json.dump(s, open(f"{od}/mix_summary.json", "w"), indent=1); print(json.dumps(s))
