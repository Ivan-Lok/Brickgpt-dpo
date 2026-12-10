#!/bin/bash
# One-shot (AI-generated, Claude cloud Controller, 2026-12-01; Fable 2 GO 10:21Z): sample scan batch b01 right after fvb_full_b01.
# The FVB daemon was told to stop after b01 (fvb_full/STOP), so harvest stays paused; afterwards the daemon is restarted unchanged.
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1
cd ~/brickgpt-project; S3=s3://brickgpt-results-collector/east/fs/home/ubuntu/brickgpt-project; MODEL=runs/final/models/prefix; b=b01
log(){ echo "$(date -u +%FT%TZ) $*"; echo "$(date -u +%FT%TZ) [fvb_scan] $*" >> runs/guard_harvest/status.txt; }
while [ ! -f fvb_full/b01_DONE ] || tmux has-session -t fvbfull_east 2>/dev/null; do sleep 30; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 5; done
t0=$(date +%s); log "scan $b sampling start"
POOL=fvb_scan/fvb_scan_${b}_chairs.jsonl FAST=1 bash harvest2/h2_run.sh fvb_scan_${b}_chairs $MODEL 0/1 2 4 &
POOL=fvb_scan/fvb_scan_${b}_tables.jsonl FAST=1 EXTRA_ARGS="--height_over 99" bash harvest2/h2_run.sh fvb_scan_${b}_tables $MODEL 0/1 2 4 &
wait; w=$(( $(date +%s) - t0 ))
python3 harvest2/fvb_scan_stats.py $b $w
for t in chairs tables; do aws s3 sync harvest2/fvb_scan_${b}_$t $S3/harvest2/fvb_scan_${b}_$t --only-show-errors; done
date -u +%FT%TZ > fvb_scan/${b}_SAMPLED; aws s3 sync fvb_scan $S3/fvb_scan --only-show-errors --exclude "west_h2ep2/*"
log "scan $b DONE wall_s=$w"
rm -f fvb_full/STOP; tmux new-session -d -s fvbfull_east "bash harvest2/fvb_full_daemon.sh >> \$HOME/nightwatch/jobs/fvb_full.log 2>&1"; log "fvb_full daemon restarted"
