"""Apply Opus conflict verdicts + pairwise filter -> mix_bonL (all) and mix_bonL_S (S only). (AI-generated, Claude, 2026-12-01)"""
import collections, json, math, os, sys
O = "/mnt/project-files/brickgpt-project/bon/full/final"
LV = {"F": 2, "R": 1, "X": 0}
pairs = {f: [json.loads(l) for l in open(f"{O}/{f}")] for f in ("train_mix.jsonl", "heldout_guard.jsonl")}
jd = {json.loads(l)["pair_id"]: json.loads(l) for l in open(f"{O}/judge_pair.jsonl")}
fl = [json.loads(l) for l in open(f"{O}/conflict/flagged.jsonl")] if os.path.exists(f"{O}/conflict/flagged.jsonl") else []
vf = f"{O}/conflict/verdicts.jsonl"
newlv = {}
if os.path.exists(vf):
    num2 = {x["num"]: x["sample_id"] for x in fl}
    for l in open(vf):
        v = json.loads(l); newlv[num2[v["num"]]] = v["level"].strip().upper()[:1]
lv = {json.loads(l)["sample_id"]: json.loads(l)["level"] for l in open(f"{O}/levels.jsonl")}
lv.update(newlv)
why = collections.Counter(); out = {}
for f, P in pairs.items():
    keep = []
    for p in P:
        j = jd.get(p["pair_id"])
        picks = [j[f"order_{o}"]["pick"] for o in ("wl", "lw")] if j else []
        if picks == ["rejected", "rejected"]: why["pairwise_both_rejected"] += 1; continue
        cw = LV.get(lv.get(p["chosen_sample"]))
        if cw is None or cw < 1: why["chosen_relabelled_X"] += 1; continue
        if p["pair_kind"] == "G":
            rl = LV.get(lv.get(p["rejected_sample"]))
            if rl is None or rl >= cw: why["G_order_broken_by_review"] += 1; continue
        p["pair_picks"] = picks; keep.append(p)
    out[f] = keep
for name, filt in (("mix_bonL", None), ("mix_bonL_S", "S")):
    d = f"{O}/{name}"; os.makedirs(d, exist_ok=True)
    for f, P in out.items():
        with open(f"{d}/{f}", "w") as h:
            for p in P:
                if filt is None or p["pair_kind"] == filt: h.write(json.dumps(p) + "\n")
    n = sum(1 for l in open(f"{d}/train_mix.jsonl"))
    ep = max(1, min(4, round(36 / math.ceil(n / 16))))
    s = dict(train=n, heldout=sum(1 for l in open(f"{d}/heldout_guard.jsonl")), dpo_ep=ep, steps=ep * math.ceil(n / 16),
             kinds=collections.Counter(json.loads(l)["pair_kind"] for l in open(f"{d}/train_mix.jsonl")),
             levels=collections.Counter(json.loads(l)["level_pair"] for l in open(f"{d}/train_mix.jsonl")), dropped=why,
             conflict_relabels=len(newlv))
    json.dump(s, open(f"{d}/mix_summary.json", "w"), indent=1); print(name, json.dumps(s))
