#!/bin/bash
# LD-DPO baseline job (AI-generated, Claude Controller 2026-12-02 01:50Z; Fable 2 spec): exact ep2/ep4 prefix recipe + ld_alpha 0.5.
# usage: bash harvest2/ld_job.sh <name> <epochs> <pairs> <queue_pid_to_CONT> <resume cmd...>
export PATH=$HOME/.local/bin:$PATH GRB_LICENSE_FILE=$HOME/gurobi.lic HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1 PYTHONPATH=src
cd ~/brickgpt-project
N=$1; EP=$2; P=$3; QPID=$4; shift 4; RESUME="$*"
R=runs/ld_train/$N; L=runs/ld_train/logs; mkdir -p $L
MD=/opt/dlami/nvme/models/$N; mkdir -p /opt/dlami/nvme/models runs/fvb_eval_models
st(){ echo "$(date -u +%FT%TZ) [$N] $*" | tee -a runs/ld_train/status.txt; }
st "start pairs=$P sha=$(sha256sum $P | cut -c1-16) n=$(wc -l < $P) epochs=$EP ld_alpha=0.5 (else = final_train.sh/arm prefix recipe)"
LD_ALPHA=0.5 uv run --no-sync python harvest2/train_wrap_ld.py --model AvaLovelace/BrickGPT --pairs $P --out $R --lr 2e-4 \
  --epochs $EP --bs 4 --grad_accum 4 --beta 0.1 --max_length 6144 --no_merge > $L/train_$N.log 2>&1; rc=$?
st "train rc=$rc | $(grep -m1 LD_ALPHA_ACTIVE $L/train_$N.log) | $(grep -m1 TRAINER_LD_ALPHA $L/train_$N.log) | $(python3 -c "import json;d=json.load(open('$R/wrap_summary.json'));print('steps',d['last_step'],'runtime',d['train_runtime_s'],'last',d['last'])" 2>&1 | tail -1)"
if [ $rc = 0 ]; then
  uv run --no-sync python runs/gates34/scripts/merge_lora.py --adapter $R --out $MD > $L/merge_$N.log 2>&1; st "merge rc=$? -> $MD"
  ln -sfn $MD runs/fvb_eval_models/$N
  aws s3 cp --quiet $R/adapter_model.safetensors s3://brickgpt-results-collector/xfer/ld/$N/adapter_model.safetensors 2>/dev/null
  st "eval start"; bash harvest2/dev131_eval.sh $N runs/fvb_eval_models/$N all; st "eval gen done rc=$?"
fi
st "resume: $RESUME"; [ -n "$RESUME" ] && eval "$RESUME"; st "resume rc=$?"
[ "$QPID" != 0 ] && kill -CONT $QPID && st "queue $QPID continued"
touch $R/LD_JOB_DONE
