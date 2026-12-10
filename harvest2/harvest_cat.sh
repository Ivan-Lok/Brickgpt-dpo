#!/bin/bash
# MULTI-CATEGORY harvest (Fable 2 on Ivan 04:16Z; copy of harvest_sft2.sh with captions data/pool_cat_<box>.jsonl, out runs/harvest_cat). Orig: SFT2 harvest (Fable 2 H4 22:06Z, red team agreed): original pipeline = brickrl.rollback_logger, AvaLovelace/BrickGPT, rs on, rollback on,
# tol 1e-6, max_regenerations 5, 3 queue workers, captions data/captions_sft2_<box>.jsonl (seeded random order, file order), FAST=1 -> same
# logger + enable_fast (smoke-test PASS only). Stops at DEADLINE (default 2026-12-02T15:00Z) or budget est >= $230; S3 every 15 min.
# AI-generated (Claude Controller) 2026-12-01.   usage: harvest_sft2.sh <east|west> <FAST 0|1>
export PATH=$HOME/.local/bin:$PATH GRB_LICENSE_FILE=$HOME/gurobi.lic HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
BOX=$1; FAST=${2:-0}; DEADLINE=${DEADLINE:-2026-12-02T15:00:00Z}; M=AvaLovelace/BrickGPT
cd ~/brickgpt-project; R=runs/harvest_cat; C=data/pool_cat_$BOX.jsonl; Q=data/queue_cat_$BOX; mkdir -p $R/logs $Q
S3=s3://brickgpt-results-collector/$BOX/fs/home/ubuntu/brickgpt-project
note(){ echo "$(date -u +%FT%TZ) $*" | tee -a $R/status_$BOX.txt; }
[ -f $R/CANCEL_$BOX ] && { note cancelled; exit 0; }
MOD=brickrl.rollback_logger; XF=""; [ "$FAST" = 1 ] && { MOD=brickrl.rollback_logger_fast; XF=--fast; }
sha256sum $C src/brickrl/rollback_logger.py src/brickrl/rollback_logger_fast.py fast_sampler/fast_sampler.py src/brickrl/build_pairs.py harvest2/harvest_sft2.sh > $R/inputs_$BOX.sha256
CMD="uv run --no-sync python -m $MOD $XF --model $M --captions $C --queue_dir $Q --worker w\$i --out $R/rollbacks_${BOX}_w\$i.jsonl --stability_tol 1e-6 --max_regenerations 5 --skip_uids_from $R/rollbacks_${BOX}_w0.jsonl $R/rollbacks_${BOX}_w1.jsonl $R/rollbacks_${BOX}_w2.jsonl"
echo "$CMD" > $R/command_$BOX.txt
note "disk free at start: $(df -h --output=avail / | tail -1 | tr -d " ") root, $(df -h --output=avail /opt/dlami/nvme 2>/dev/null | tail -1 | tr -d " ") nvme"
note "start box=$BOX fast=$FAST captions=$(wc -l < $C) deadline=$DEADLINE module=$MOD"
end=$(date -d $DEADLINE +%s)
worker(){ local i=$1
  for a in $(seq 1 20); do
    [ $(date +%s) -ge $end ] && return 0; [ -f $R/CANCEL_$BOX ] && return 0
    eval "$CMD" 2>> $R/logs/${BOX}_w$i.err >> $R/logs/${BOX}_w$i.log; rc=$?
    note "worker w$i exit=$rc (attempt $a), rows=$(wc -l < $R/rollbacks_${BOX}_w$i.jsonl 2>/dev/null || echo 0)"
    [ $rc -eq 0 ] && return 0; sleep 30
  done; }
uv run python -c "pass" > /dev/null 2>&1
# deferred dev131 renders drain alongside the harvest (Fable 2 23:05Z: renders after the night's last gen)
true || tmux has-session -t renderq 2>/dev/null || tmux new-session -d -s renderq "bash harvest2/render_queue.sh > /home/ubuntu/nightwatch/jobs/render_queue.log 2>&1"
pids=(); for i in 0 1 2; do worker $i & pids+=($!); done
# watchdog: deadline / budget / cancel; S3 + KEEP_ALIVE; gpu csv
t_s3=0
while true; do
  alive=0; for p in "${pids[@]}"; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break
  now=$(date +%s); touch /home/ubuntu/KEEP_ALIVE
  echo "$(date -u +%T),$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')" >> $R/gpu_$BOX.csv
  est=$(python3 -c "print(round(160 + 2*1.212*($now - $(date -d 2026-12-01T20:45:00Z +%s))/3600, 1))")
  stop=""; [ $now -ge $end ] && stop=deadline; [ -f $R/CANCEL_$BOX ] && stop=cancel; python3 -c "import sys; sys.exit(0 if $est >= 230 else 1)" && stop="budget est \$$est"
  freeg=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); [ "$freeg" -lt 3 ] && stop="DISK free ${freeg}G < 3G (paused; resumable, rerun same command)"
  if [ -n "$stop" ]; then note "STOP ($stop): killing workers"; pkill -f "rollback_logger.*pool_cat_$BOX" ; sleep 20; break; fi
  if [ $((now - t_s3)) -ge 900 ]; then aws s3 sync $R $S3/$R --only-show-errors --exclude "smoke/*"; t_s3=$now; note "s3 sync rows=$(cat $R/rollbacks_${BOX}_w*.jsonl 2>/dev/null | wc -l) est=\$$est"; fi
  sleep 60
done
for p in "${pids[@]}"; do wait $p; done
note "harvest end rows=$(cat $R/rollbacks_${BOX}_w*.jsonl 2>/dev/null | wc -l)"
aws s3 sync $R $S3/$R --only-show-errors; aws s3 sync $Q $S3/$Q --only-show-errors
echo "$(date -u +%FT%TZ)" | aws s3 cp - s3://brickgpt-results-collector/xfer/cat/DONE_$BOX; touch $R/HARVEST_DONE_$BOX; note "HARVEST_DONE_$BOX synced"
