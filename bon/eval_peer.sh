#!/bin/bash
# Peer half of a split 131 eval (AI-generated, Claude, 2026-12-01).
#   usage: bash bon/eval_peer.sh <arm> <split s3 prefix> <SH0> <NS> <K> [wait-file before GPU use] [gate file to touch when done]
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1
cd ~/brickgpt-project || exit 1
arm=$1; S3=$2; SH0=$3; NS=$4; K=$5; WAITF=$6; GATE=$7
G=runs/guard_harvest; MD=$G/models_peer/$arm; R=$G/eval_peer/$arm; L=$G/logs; mkdir -p $MD $R $L
echo "$(date -u +%FT%TZ) [peer $arm] waiting for model" >> $G/status.txt
until aws s3 ls $S3/model/READY >/dev/null 2>&1; do sleep 30; done
[ -n "$WAITF" ] && while [ ! -f "$WAITF" ]; do sleep 30; done
aws s3 cp $S3/model/ $MD/ --recursive --only-show-errors --exclude READY
echo "$(date -u +%FT%TZ) [peer $arm] model in, eval shards $SH0..$((SH0+K-1)) of $NS" >> $G/status.txt
pids=()
for i in $(seq $SH0 $((SH0 + K - 1))); do
  uv run --no-sync python -m brickrl.run_baseline --setting rs --eval runs/final/data/eval_tablechair.json --limit 131 --out $R \
    --model $MD --seed 42 --shard $i --num_shards $NS >> $L/eval_peer_${arm}_s$i.log 2>&1 &
  pids+=($!)
done
( while kill -0 ${pids[0]} 2>/dev/null || kill -0 ${pids[1]} 2>/dev/null || kill -0 ${pids[2]} 2>/dev/null; do
    aws s3 sync $R/generations/ $S3/gens/ --only-show-errors; sleep 60; done ) &
for p in "${pids[@]}"; do wait $p; done
aws s3 sync $R/generations/ $S3/gens/ --only-show-errors
echo "$(date -u +%FT%TZ) [peer $arm] done $(ls $R/generations | wc -l) gens" >> $G/status.txt
[ -n "$GATE" ] && date -u +%FT%TZ > $GATE
