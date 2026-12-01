#!/bin/bash
# Final level-pair build (AI-generated, Claude, 2026-12-01). Sync boxes -> scores -> abs3 -> level pairs -> conflict sheets -> pairwise judge.
set -e
SP=/tmp/claude-0/-home-user/c0a5566c-2297-5645-af74-63c449b3bb88/scratchpad; B=$SP/bon; L=$SP/full; O=/mnt/project-files/brickgpt-project/bon/full/final
mkdir -p $O
# reuse the sync + merge + bon_pairs(scores) part of bon_batch.sh (everything before the abs step)
sed -n '1,/^cp \$L\/pairs\/summary.json/p' $B/bon_batch.sh | sed "s#^O=.*#O=$O#" > $SP/sync_only.sh
bash $SP/sync_only.sh final
cd $L
python3 - $B/prefix_pool.jsonl <<'EOP'
import json,sys
o={json.loads(l)["prefix_id"]:json.loads(l)["order"] for l in open(sys.argv[1])}
r=[l for l in open("samples_merged.jsonl") if o[json.loads(l)["prefix_id"]]<245]
open("samples_merged.jsonl","w").writelines(r); print("round-1 samples",len(r))
EOP
export BON_JUDGE_MODE=low
python3 $B/bon_levels.py abs3 --samples samples_merged.jsonl --pool $B/prefix_pool.jsonl --renders renders/bon --gt_renders renders/gt --cache levels.jsonl --out levels.new --workers 24 && mv levels.new levels.jsonl
python3 $B/bon_levels.py pairs --samples samples_merged.jsonl --scores pairs/scores.jsonl --levels levels.jsonl --pool $B/prefix_pool.jsonl --out_dir pairsL
python3 $B/bon_conflict.py pairsL levels.jsonl pairs/scores.jsonl renders/bon renders/gt $B/prefix_pool.jsonl $O/conflict
python3 $B/bon_judge.py deepseek --pairs pairsL/train_mix.jsonl pairsL/heldout_guard.jsonl --pool $B/prefix_pool.jsonl --renders renders/bon --gt_renders renders/gt --out pairsL/judge_pair.jsonl --workers 24 > pairsL/judge_pair.log
cp levels.jsonl pairsL/* $O/
echo FINAL_BUILD_OK
