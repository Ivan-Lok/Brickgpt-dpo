#!/bin/bash
# Final run, part A (Ivan's go, coordinator brief 2026-11-28 23:32 UTC): 4 DPO models on all pairs, beta 0.1, 2 epochs,
# bs 4 x ga 4, max_length 6144, lr 2e-4: local_m5, shuffled control, prefix (lr not tuned), seq (lr not tuned).
# A log every step (train_wrap.py). Writes runs/final/TRAIN_DONE. (AI-generated runner; see AI_USE_LOG.md.)
export PATH=$HOME/.local/bin:$PATH GRB_LICENSE_FILE=$HOME/gurobi.lic HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
M=AvaLovelace/BrickGPT
cd ~/brickgpt-project || exit 1
F=runs/final; D=$F/data; L=$F/logs; W=runs/gates_pilot/scripts; mkdir -p $L $F/train
note() { echo "$(date -u +%FT%TZ) $*" >> $F/status.txt; }
uv run python -c "pass" > /dev/null 2>&1
uv run --no-sync python $F/scripts/prep_final.py --out_dir $D > $L/prep.log 2>&1 || { note "FAILED prep"; date -u > $F/TRAIN_FAILED; exit 1; }
note "prep: $(tr -d '\n ' < $D/prep_summary.json)"
for spec in local_m5:train_local_m5 shuffled:train_local_m5_shuffled prefix:train_prefix seq:train_seq; do
  name=${spec%%:*}; file=${spec#*:}
  R=$F/train/$name
  uv run --no-sync python $W/train_wrap.py --model $M --pairs $D/$file.jsonl --out $R --lr 2e-4 --epochs 2 --bs 4 \
    --grad_accum 4 --beta 0.1 --max_length 6144 --no_merge > $L/train_$name.log 2>&1 \
    || { note "FAILED train $name (see $L/train_$name.log)"; date -u > $F/TRAIN_FAILED; exit 1; }
  rm -rf $R/checkpoint-*
  note "trained $name: $(python3 -c "import json; d=json.load(open('$R/wrap_summary.json')); print(d['s_per_step'], 's/step', d['train_runtime_s'], 's', d['peak_alloc_gib'], 'GiB, last loss', d['last']['loss'])")"
done
date -u +%FT%TZ > $F/TRAIN_DONE
note "TRAIN_DONE"
