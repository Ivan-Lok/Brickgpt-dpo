#!/bin/bash
# Best-of-N sampling launcher for one box (AI-generated, Claude, 2026-11-30).
#   usage: [MIN_ORDER=k] bash bon/bon_run.sh <tag> <model dir> <box share i/M> [workers=3] [n=6] [max_order]
#   e.g.   bash bon/bon_run.sh ep2 runs/final/models/prefix 0/2 3 6
# Output (never deleted): bon/<tag>/samples_<box>_w<k>.jsonl, events_<box>_w<k>.jsonl, logs; marker bon/<tag>/DONE_<box>.
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1
cd ~/brickgpt-project || exit 1
tag=$1; model=$2; share=$3; K=${4:-3}; N=${5:-6}; MO=${6:-}
box=$(hostname); D=bon/$tag; mkdir -p $D/logs
[ -f $model/model.safetensors ] || { echo "no model $model"; exit 1; }
sha256sum bon/bon_sample.py bon/prefix_pool.jsonl $model/model.safetensors > $D/inputs_${box}.sha256
echo "$(date -u +%FT%TZ) start tag=$tag model=$model share=$share K=$K N=$N max_order=$MO" >> $D/status.txt
pids=()
for k in $(seq 0 $((K - 1))); do
  PYTHONPATH=src uv run --no-sync python bon/bon_sample.py --pool bon/prefix_pool.jsonl --model $model \
    --out $D/samples_${box}_w$k.jsonl --events $D/events_${box}_w$k.jsonl --queue_dir $D/queue_$box --worker w$k \
    --n $N --share $share ${MO:+--max_order $MO} ${MIN_ORDER:+--min_order $MIN_ORDER} >> $D/logs/${box}_w$k.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
echo "$(date -u +%FT%TZ) done $(cat $D/samples_${box}_w*.jsonl | wc -l) samples" >> $D/status.txt
date -u +%FT%TZ > $D/DONE_${DONE_TAG:-}$box
