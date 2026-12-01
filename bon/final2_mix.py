"""Final v2 mix: S/L all; G kept unless pairwise both-rejected AND Opus says rejected/U; F>X duplicated. (AI-generated, Claude)"""
import collections, json, math, os
F = "/mnt/project-files/brickgpt-project/bon/full/final2"; P = "/tmp/claude-0/-home-user/c0a5566c-2297-5645-af74-63c449b3bb88/scratchpad/full/pairsF"
dis = {json.loads(l)["pair_id"] for l in open(f"{P}/G_disagree.jsonl")} if os.path.exists(f"{P}/G_disagree.jsonl") else set()
ver = {}
if os.path.exists(f"{F}/G_review/verdicts.jsonl"):
    key = json.load(open(f"{F}/G_review/key.json"))
    for l in open(f"{F}/G_review/verdicts.jsonl"):
        v = json.loads(l); k = key[str(v["num"])]
        ver[k["pair_id"]] = {"A": k["A"], "B": "rejected" if k["A"] == "chosen" else "chosen"}.get(v["pick"], "U")
why = collections.Counter(); out = {}
for f in ("train_mix.jsonl", "heldout_guard.jsonl"):
    keep = []
    for l in open(f"{P}/{f}"):
        p = json.loads(l)
        if p["pair_id"] in dis and ver.get(p["pair_id"], "U") != "chosen":
            why["G_dropped_by_review"] += 1; continue
        keep.append(p)
        if p["level_pair"] == "F>X" and f == "train_mix.jsonl":
            keep.append(dict(p, pair_id=p["pair_id"] + "_dup")); why["FX_duplicated"] += 1
    out[f] = keep
for name, filt in (("mix_bonL2", None), ("mix_bonL2_S", "S")):
    d = f"{F}/{name}"; os.makedirs(d, exist_ok=True)
    for f, rows in out.items():
        with open(f"{d}/{f}", "w") as h:
            for p in rows:
                if filt is None or p["pair_kind"] == filt: h.write(json.dumps(p) + "\n")
    n = sum(1 for _ in open(f"{d}/train_mix.jsonl")); spe = math.ceil(n / 16)
    ep = max(1, min(4, round(36 / spe)))
    s = dict(train=n, heldout=sum(1 for _ in open(f"{d}/heldout_guard.jsonl")), dpo_ep=ep, steps=ep * spe,
             kinds=collections.Counter(json.loads(l)["pair_kind"] for l in open(f"{d}/train_mix.jsonl")),
             levels=collections.Counter(json.loads(l)["level_pair"] for l in open(f"{d}/train_mix.jsonl")), notes=why)
    json.dump(s, open(f"{d}/mix_summary.json", "w"), indent=1); print(name, json.dumps(s))
