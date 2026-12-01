#!/bin/bash
# Breadth harvest launcher (AI-generated, Claude, 2026-12-01). Same as bon/bon_run.sh but h2_sample.py + new-caption pool.
#   usage: bash harvest2/h2_run.sh <tag> <model dir> <box share i/M> [workers=5] [n=2] [max_order]
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1
cd ~/brickgpt-project || exit 1
tag=$1; model=$2; share=$3; K=${4:-5}; N=${5:-2}; MO=${6:-}
POOL=${POOL:-data/pool_new_captions.jsonl}
box=$(hostname); D=harvest2/$tag; mkdir -p $D/logs
[ -f $model/model.safetensors ] || { echo "no model $model"; exit 1; }
sha256sum harvest2/h2_sample.py $POOL $model/model.safetensors > $D/inputs_${box}.sha256
echo "$(date -u +%FT%TZ) start tag=$tag model=$model share=$share K=$K N=$N max_order=$MO pool=$POOL" >> $D/status.txt
pids=()
for k in $(seq 0 $((K - 1))); do
  PYTHONPATH=src uv run --no-sync python harvest2/h2_sample.py --pool $POOL --model $model \
    --out $D/samples_${box}_w$k.jsonl --events $D/events_${box}_w$k.jsonl --queue_dir $D/queue_$box --worker w$k \
    ${FAST:+--fast} --n $N --share $share ${MO:+--max_order $MO} >> $D/logs/${box}_w$k.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
echo "$(date -u +%FT%TZ) done $(cat $D/samples_${box}_w*.jsonl | wc -l) samples" >> $D/status.txt
date -u +%FT%TZ > $D/DONE_$box
