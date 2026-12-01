#!/bin/bash
# FVB full-run batch daemon on East (AI-generated, Claude cloud Controller, 2026-12-01; Fable 2 standing order).
# Inbox: fvb_full/inbox/fvb_full_bNN_{chairs,tables}.jsonl (pushed by the Controller from the shared folder).
# Per batch: CPU Gurobi tol0 prefix check (harvest keeps running) -> drop unstable -> pause harvest -> sample N=4 ep2 fast
# (chairs normal height stop, tables --height_over 99; K=2 each; tags fvb_full_bNN_{chairs,tables}) -> stats + S3 -> marker.
# When no batch is pending, East harvest2 h2ep2 0/2 N=1 runs in tmux h2n1_east. h2_run.sh is used unchanged.
# v2 (10:50Z, Fable 2 standing GO for scan batches): after flagged batches, samples scan pools
# fvb_scan/queue/fvb_scan_bNN_{chairs,tables}.jsonl (already Gurobi-checked by fvb_scan.py; no re-check), tags fvb_scan_bNN_*,
# stats fvb_scan/bNN_sample_stats.json, marker fvb_scan/bNN_SAMPLED.
# Stop the daemon: touch fvb_full/STOP.
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1
cd ~/brickgpt-project; mkdir -p fvb_full/inbox
S3=s3://brickgpt-results-collector/east/fs/home/ubuntu/brickgpt-project
MODEL=runs/final/models/prefix
log(){ echo "$(date -u +%FT%TZ) $*"; echo "$(date -u +%FT%TZ) [fvb_full] $*" >> runs/guard_harvest/status.txt; }
H2PAT="harvest2/h2ep2/samp""les_"
harvest_on(){ [ -n "$(ps -eo args | grep -F "$H2PAT" | grep -v grep)" ]; }
start_harvest(){ harvest_on && return; tmux kill-session -t h2n1_east 2>/dev/null
  tmux new-session -d -s h2n1_east "FAST=1 bash harvest2/h2_run.sh h2ep2 $MODEL 0/2 4 1 >> \$HOME/nightwatch/jobs/h2n1_east.log 2>&1"; log "harvest h2ep2 0/2 N=1 started"; }
stop_harvest(){
  for p in $(ps -eo pid,args | grep -F "$H2PAT" | grep -v grep | awk '{print $1}'); do kill $p 2>/dev/null; done
  for i in $(seq 1 30); do harvest_on || break; sleep 2; done
  tmux kill-session -t h2n1_east 2>/dev/null; tmux kill-session -t p2_east 2>/dev/null
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 5; done; log "harvest paused for FVB batch"; }
check_batch(){ b=$1
  for t in chairs tables; do
    f=fvb_full/inbox/fvb_full_${b}_$t.jsonl; [ -f $f ] || continue
    [ -f fvb_full/${b}_${t}_dropped.json ] && continue
    nice -n 5 env PYTHONPATH=src uv run --no-sync python harvest2/fvb_check.py $f fvb_full/${b}_${t}_prefix_check.jsonl > fvb_full/${b}_${t}_check.log 2>&1
    python3 harvest2/fvb_clean.py $f fvb_full/${b}_${t}_prefix_check.jsonl fvb_full/${b}_${t}_clean.jsonl fvb_full/${b}_${t}_dropped.json
  done; touch fvb_full/${b}_CHECKED; log "$b prefix check done"; }
sample_batch(){ b=$1; t0=$(date +%s); log "$b sampling start"
  [ -s fvb_full/${b}_chairs_clean.jsonl ] && POOL=fvb_full/${b}_chairs_clean.jsonl FAST=1 bash harvest2/h2_run.sh fvb_full_${b}_chairs $MODEL 0/1 2 4 &
  [ -s fvb_full/${b}_tables_clean.jsonl ] && POOL=fvb_full/${b}_tables_clean.jsonl FAST=1 EXTRA_ARGS="--height_over 99" bash harvest2/h2_run.sh fvb_full_${b}_tables $MODEL 0/1 2 4 &
  wait; w=$(( $(date +%s) - t0 ))
  python3 harvest2/fvb_batch_stats.py $b $w
  for t in chairs tables; do [ -d harvest2/fvb_full_${b}_$t ] && aws s3 sync harvest2/fvb_full_${b}_$t $S3/harvest2/fvb_full_${b}_$t --only-show-errors; done
  aws s3 sync fvb_full $S3/fvb_full --only-show-errors --exclude "inbox/*"
  date -u +%FT%TZ > fvb_full/${b}_DONE; aws s3 cp fvb_full/${b}_DONE $S3/fvb_full/${b}_DONE --only-show-errors
  log "$b DONE wall_s=$w"; }
scan_batch(){ b=$1; t0=$(date +%s); log "scan $b sampling start"
  [ -s fvb_scan/queue/fvb_scan_${b}_chairs.jsonl ] && POOL=fvb_scan/queue/fvb_scan_${b}_chairs.jsonl FAST=1 bash harvest2/h2_run.sh fvb_scan_${b}_chairs $MODEL 0/1 2 4 &
  [ -s fvb_scan/queue/fvb_scan_${b}_tables.jsonl ] && POOL=fvb_scan/queue/fvb_scan_${b}_tables.jsonl FAST=1 EXTRA_ARGS="--height_over 99" bash harvest2/h2_run.sh fvb_scan_${b}_tables $MODEL 0/1 2 4 &
  wait; w=$(( $(date +%s) - t0 ))
  python3 harvest2/fvb_scan_stats.py $b $w
  for t in chairs tables; do [ -d harvest2/fvb_scan_${b}_$t ] && aws s3 sync harvest2/fvb_scan_${b}_$t $S3/harvest2/fvb_scan_${b}_$t --only-show-errors; done
  date -u +%FT%TZ > fvb_scan/${b}_SAMPLED; aws s3 sync fvb_scan $S3/fvb_scan --only-show-errors --exclude "west_h2ep2/*"
  log "scan $b DONE wall_s=$w"; }
pending_scan(){ for f in $(ls fvb_scan/queue/fvb_scan_b*_*.jsonl 2>/dev/null | sort); do b=$(basename $f | sed -E 's/fvb_scan_(b[0-9]+)_.*/\1/'); [ -f fvb_scan/${b}_SAMPLED ] || echo $b; done | sort -u; }
pending(){ for f in $(ls fvb_full/inbox/fvb_full_b*_*.jsonl 2>/dev/null | sort); do b=$(basename $f | sed -E 's/fvb_full_(b[0-9]+)_.*/\1/'); [ -f fvb_full/${b}_DONE ] || echo $b; done | sort -u; }
log "daemon start"
while [ ! -f fvb_full/STOP ]; do
  P=$(pending); SC=$(pending_scan)
  if [ -z "$P" ] && [ -n "$SC" ]; then
    for f in fvb_scan/queue/fvb_scan_*.jsonl; do while [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 60 ]; do sleep 10; done; done
    for b in $SC; do stop_harvest; scan_batch $b; done; continue; fi
  if [ -z "$P" ]; then start_harvest; sleep 60; continue; fi
  for b in $P; do
    # wait until the inbox files are at least 60 s old (copy finished)
    for f in fvb_full/inbox/fvb_full_${b}_*.jsonl; do while [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 60 ]; do sleep 10; done; done
    [ -f fvb_full/${b}_CHECKED ] || check_batch $b
  done
  for b in $P; do stop_harvest; sample_batch $b; done
done
log "daemon stopped (STOP file)"
