#!/bin/bash
# after Opus solid verdicts: override -> pairs -> G pairwise -> sheets of G both-rejected
set -e
SP=/tmp/claude-0/-home-user/c0a5566c-2297-5645-af74-63c449b3bb88/scratchpad; B=$SP/bon; L=$SP/full; F=/mnt/project-files/brickgpt-project/bon/full/final2
cd $L
python3 - <<'EOP'
import json
D="/mnt/project-files/brickgpt-project/bon/full/final/solid_review"
idx={x["num"]:x["sample_id"] for x in json.load(open(f"{D}/index.json"))}
with open("override.jsonl","w") as f:
    for l in open(f"{D}/verdicts.jsonl"):
        v=json.loads(l)
        if v["num"] in idx: f.write(json.dumps(dict(sample_id=idx[v["num"]],level=v["level"].strip().upper()))+"\n")
EOP
python3 $B/bon_levels.py pairs --samples samples_merged.jsonl --scores pairs/scores.jsonl --levels levels.jsonl --solid solid.jsonl --override override.jsonl --pool $B/prefix_pool.jsonl --out_dir pairsF
cat pairsF/train_mix.jsonl pairsF/heldout_guard.jsonl | python3 -c "
import json,sys
for l in sys.stdin:
    if json.loads(l)['pair_kind']=='G': print(l,end='')" > pairsF/G.jsonl
export BON_JUDGE_MODE=low
python3 $B/bon_judge.py deepseek --pairs pairsF/G.jsonl --pool $B/prefix_pool.jsonl --renders renders/bon --gt_renders renders/gt --out pairsF/judge_G.jsonl --workers 30 2>&1 | grep -v -i warn | grep -v 'fig =' | tail -4
python3 - <<'EOP'
import json
G=[json.loads(l) for l in open("pairsF/G.jsonl")]; J={json.loads(l)["pair_id"]:json.loads(l) for l in open("pairsF/judge_G.jsonl")}
bad=[g for g in G if [J[g["pair_id"]][f"order_{o}"]["pick"] for o in ("wl","lw")]==["rejected","rejected"]]
open("pairsF/G_disagree.jsonl","w").writelines(json.dumps(g)+"\n" for g in bad); print("G",len(G),"disagree",len(bad))
EOP
mkdir -p $F
[ -s pairsF/G_disagree.jsonl ] && python3 $B/bon_judge.py sheets --pairs pairsF/G_disagree.jsonl --pool $B/prefix_pool.jsonl --renders renders/bon --gt_renders renders/gt --out_dir $F/G_review --per_sheet 4 2>&1 | grep -v -i warn | grep -v 'fig =' || true
cp levels.jsonl solid.jsonl override.jsonl pairsF/* $F/ 2>/dev/null || true
echo G_SHEETS_READY
