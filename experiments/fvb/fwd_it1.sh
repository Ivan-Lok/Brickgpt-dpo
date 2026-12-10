#!/bin/bash
# Forward-only Δlogp passes (AI-generated, Claude cloud Controller, 2026-12-01; Fable 2 14:59Z). West; pauses harvest briefly.
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1 PYTHONPATH=src
cd ~/brickgpt-project; I=runs/fvb_train_inputs/it1_1418; R=runs/fvb_train/it1_1418; M=runs/final/models/prefix; E4=runs/guard_harvest/models/prefix_ep4; O=$R/fwd; mkdir -p $O
log(){ echo "$(date -u +%FT%TZ) [fwd_it1] $*" | tee -a $R/status.txt; }
H2PAT="harvest2/h2ep2/samp""les_"; tmux kill-session -t h2n1_west 2>/dev/null
for p in $(ps -eo pid,args | grep -F "$H2PAT" | grep -v grep | awk '{print $1}'); do kill $p 2>/dev/null; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 5; done; log "harvest paused"; t0=$(date +%s)
P="uv run --no-sync python harvest2/fvb_dlogp_epochs.py $M"
$P $I/fvb_train.jsonl $O/FVB_phys_on_own_train.json $(ls -d $R/FVB_phys/checkpoint-* | sort -t- -k2 -n) > $O/l1.log 2>&1; log "i FVB rc=$?"
$P $I/stab_h2_train.jsonl $O/stab_h2_on_own_train.json $(ls -d $R/stab_h2/checkpoint-* | sort -t- -k2 -n) > $O/l2.log 2>&1; log "i stab rc=$?"
$P $I/fvb_heldout.jsonl $O/ep4_on_fvb_heldout.json $E4 > $O/l3.log 2>&1; log "ii fvb rc=$?"
$P $I/stab_h2_heldout.jsonl $O/ep4_on_stab_h2_heldout.json $E4 > $O/l4.log 2>&1; log "ii stab rc=$?"
log "fwd done wall_s=$(( $(date +%s) - t0 ))"
aws s3 sync $O s3://brickgpt-results-collector/west/fs/home/ubuntu/brickgpt-project/$O --only-show-errors; touch $O/FWD_DONE
tmux new-session -d -s h2n1_west "( FAST=1 bash harvest2/h2_run.sh h2ep2 $M 1/2 4 1 ) >> \$HOME/nightwatch/jobs/h2n1.log 2>&1"; log "harvest resumed"
