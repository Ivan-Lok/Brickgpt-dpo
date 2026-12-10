#!/bin/bash
# Step d: build_pairs twice (default, and --drop_empty_prefix), with the new defaults (max_tokens 6144, aligned IoU),
# plus stats-only counterfactual runs for the token cap (0 = off, 4096, 3500) into scratch dirs.
# (AI-generated runner, 2026-11-28; see AI_USE_LOG.md.)  usage: d_build_pairs.sh [max_tokens] [rollback file prefix]
source ~/brickgpt-project/runs/gates_pilot/scripts/env.sh
MT=${1:-6144}; RBP=${2:-data/rollbacks_pilot_tol_}; G=runs/gates_pilot; L=$G/logs
RB=$(ls ${RBP}[0-9].jsonl)
echo "rollbacks: $RB" > $L/d_inputs.txt
uv run python -c "pass" > /dev/null 2>&1      # sync once; the runs below use --no-sync
uv run --no-sync python -m brickrl.build_pairs --rollbacks $RB --out_dir data/pairs_pilot --m 1 5 20 \
  --max_tokens $MT > $L/d_build_pairs.log 2>&1; echo "EXIT=$?" >> $L/d_build_pairs.log
uv run --no-sync python -m brickrl.build_pairs --rollbacks $RB --out_dir data/pairs_pilot_noempty --m 1 5 20 \
  --max_tokens $MT --drop_empty_prefix > $L/d_build_pairs_noempty.log 2>&1; echo "EXIT=$?" >> $L/d_build_pairs_noempty.log
for cap in 0 4096 3500; do
  uv run --no-sync python -m brickrl.build_pairs --rollbacks $RB --out_dir $G/bp_counterfactual/cap$cap --m 5 \
    --max_tokens $cap > $L/d_bp_cap$cap.log 2>&1
done
uv run --no-sync python -m brickrl.build_pairs --rollbacks $RB --out_dir $G/bp_counterfactual/raw_iou --m 5 \
  --max_tokens $MT --no_iou_align > $L/d_bp_raw_iou.log 2>&1
echo done > $L/d_DONE
