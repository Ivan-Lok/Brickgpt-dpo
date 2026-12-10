#!/bin/bash
# Final v2 build (AI-generated, Claude, 2026-12-01): sync -> scores -> abs3 -> solid -> pairs(solid+override) -> G pairwise -> Opus sheets.
set -e
SP=/tmp/claude-0/-home-user/c0a5566c-2297-5645-af74-63c449b3bb88/scratchpad; B=$SP/bon; L=$SP/full; F=/mnt/project-files/brickgpt-project/bon/full/final2
mkdir -p $F
sed -n '1,/^cp \$L\/pairs\/summary.json/p' $B/bon_batch.sh > $SP/sync_only.sh
bash $SP/sync_only.sh final2 > $L/final2_sync.log 2>&1
cd $L
python3 - $B/prefix_pool.jsonl <<'EOP'
import json,sys
o={json.loads(l)["prefix_id"]:json.loads(l)["order"] for l in open(sys.argv[1])}
r=[l for l in open("samples_merged.jsonl") if o[json.loads(l)["prefix_id"]]<245]
open("samples_merged.jsonl","w").writelines(r); print("round-1 samples",len(r),"prefixes",len({json.loads(l)["prefix_id"] for l in r}))
EOP
export BON_JUDGE_MODE=low
python3 $B/bon_levels.py abs3 --samples samples_merged.jsonl --pool $B/prefix_pool.jsonl --renders renders/bon --gt_renders renders/gt --cache levels.jsonl --out levels.new --workers 30 2>&1 | grep -v -i warn | grep -v 'fig =' ; mv levels.new levels.jsonl
python3 $B/bon_levels.py solid --samples samples_merged.jsonl --pool $B/prefix_pool.jsonl --renders renders/bon --gt_renders renders/gt --levels levels.jsonl --scores_for_solid pairs/scores.jsonl --cache solid.jsonl --out solid.new --workers 30 2>&1 | grep -v -i warn | grep -v 'fig =' ; mv solid.new solid.jsonl
python3 - <<'EOP'
import json
D="/mnt/project-files/brickgpt-project/bon/full/final/solid_review"
json.dump([x["sample_id"] for x in json.load(open(f"{D}/index.json"))], open("solid_done.json","w"))
EOP
python3 $B/solid_sheets.py solid.jsonl samples_merged.jsonl renders/bon renders/gt $B/prefix_pool.jsonl /mnt/project-files/brickgpt-project/bon/full/final/solid_review solid_done.json 2>&1 | grep -v -i warn | grep -v 'fig ='
echo SOLID_SHEETS_READY
