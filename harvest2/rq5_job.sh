#!/bin/bash
# RQ5 paired rollback-ON eval on dev131 (Fable 3 19:21Z + red team; OPEN_CONCERNS #2). EVAL_ONLY - never use for training pairs.
# Same logger + settings as harvest (rollback_logger[_fast], tol 1e-6, max_regenerations 5, max_bricks 2000), seed 42, 3 queue workers, same box.
# Step 0: fast-vs-upstream replay check on 3 prompts with LD-72 (rollback on); mismatch -> upstream for everything. Then LD-72, then SFT. Then resume R2 harvest.
# AI-generated (Claude Controller) 2026-12-02.
export PATH=$HOME/.local/bin:$PATH GRB_LICENSE_FILE=$HOME/gurobi.lic HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
cd ~/brickgpt-project; O=runs/rq5_EVAL_ONLY; mkdir -p $O; Q=runs/devcat/queue_east.txt; C=data/rq5_dev131_EVAL_ONLY.jsonl
note(){ echo "$(date -u +%FT%TZ) [rq5] $*" | tee -a $Q $O/status.txt; }
while pgrep -f "rollback_logger|run_baseline|train_wrap" > /dev/null; do sleep 20; done
python3 harvest2/rq5_caps.py > /dev/null; note "captions $(wc -l < $C) sha $(sha256sum $C | cut -c1-16)"
LD=$(readlink -f runs/fvb_eval_models/ld_prefix_72); SFT=AvaLovelace/BrickGPT
COMMON="--captions $C --stability_tol 1e-6 --max_regenerations 5 --seed 42"
mkdir -p $O/replay; for m in fast up; do [ $m = fast ] && MOD="brickrl.rollback_logger_fast --fast" || MOD=brickrl.rollback_logger
  uv run --no-sync python -m $MOD --model $LD $COMMON --limit 3 --out $O/replay/ld72_$m.jsonl > $O/replay/$m.log 2>&1; done
python3 harvest2/rq5_cmp.py $O/replay/ld72_fast.jsonl $O/replay/ld72_up.jsonl > $O/replay/cmp.txt 2>&1; ok=$?; note "replay check: $(cat $O/replay/cmp.txt | tail -1)"
[ $ok = 0 ] && { MOD="brickrl.rollback_logger_fast --fast"; S=fast; } || { MOD=brickrl.rollback_logger; S=upstream; }
note "sampler for RQ5 = $S"
for pair in "ld72 $LD" "sft $SFT"; do set -- $pair; n=$1; M=$2; D=$O/$n; mkdir -p $D/queue
  note "start $n model=$M"; t0=$(date +%s)
  for i in 0 1 2; do uv run --no-sync python -m $MOD --model $M $COMMON --queue_dir $D/queue --worker w$i --out $D/rollbacks_w$i.jsonl > $D/w$i.log 2> $D/w$i.err & done; wait
  note "done $n rows=$(cat $D/rollbacks_w*.jsonl | wc -l) wall_s=$(( $(date +%s) - t0 ))"
  aws s3 sync $O s3://brickgpt-results-collector/east/fs/home/ubuntu/brickgpt-project/$O --only-show-errors
done
touch $O/RQ5_DONE; note "RQ5_DONE -> resume R2 harvest"
rm -f runs/harvest_r2/CANCEL_east
DEADLINE=2026-12-03T12:00:00Z exec bash harvest2/harvest_r2.sh east 1 $LD
