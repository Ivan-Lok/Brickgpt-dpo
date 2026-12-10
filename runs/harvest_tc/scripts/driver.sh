#!/bin/bash
# Main harvest, table + chair (Ivan's choice; coordinator brief 2026-11-28 08:49 UTC).
# 3 queue workers (rollback_logger --queue_dir, longest first, tol 1e-6, max_regen 5), then build_pairs (pilot tol-1e-6
# + tc rollbacks) and pair_quality --tols 1e-6. The machine is then left idle so auto_shutdown.sh stops it.
# A worker that exits non-zero is restarted (max 3 attempts); a restarted worker releases its own unfinished claims.
# (AI-generated runner; see AI_USE_LOG.md.)   Run in tmux:  tmux new-session -d -s harvest "bash runs/harvest_tc/scripts/driver.sh"
export PATH=$HOME/.local/bin:$PATH GRB_LICENSE_FILE=$HOME/gurobi.lic HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
M=AvaLovelace/BrickGPT
cd ~/brickgpt-project || exit 1
R=runs/harvest_tc; mkdir -p $R logs data/queue_tc
note() { echo "$(date -u +%FT%TZ) $*" >> $R/status.txt; }
note "start: $(wc -l < data/captions_tablechair.jsonl) captions in data/captions_tablechair.jsonl"
uv run python -c "pass" > /dev/null 2>&1      # one sync; the parallel workers use --no-sync (no bpy reinstall race)

( while true; do
    echo "$(date -u +%T),$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')" >> $R/gpu.csv
    sleep 30
  done ) &
smi=$!

worker() {
  local i=$1 rc=1
  for attempt in 1 2 3; do
    uv run --no-sync python -m brickrl.rollback_logger --model $M --captions data/captions_tablechair.jsonl \
      --queue_dir data/queue_tc --worker w$i --out data/rollbacks_tc_w$i.jsonl --longest_first \
      --stability_tol 1e-6 --max_regenerations 5 \
      --skip_uids_from data/rollbacks_pilot*.jsonl data/rollbacks_tc_w0.jsonl data/rollbacks_tc_w1.jsonl data/rollbacks_tc_w2.jsonl \
      2>> logs/tc_w$i.err >> logs/tc_w$i.log
    rc=$?
    note "worker w$i exit=$rc (attempt $attempt), rows=$(wc -l < data/rollbacks_tc_w$i.jsonl 2>/dev/null || echo 0)"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return $rc
}
: > logs/tc_w0.log; : > logs/tc_w1.log; : > logs/tc_w2.log
: > logs/tc_w0.err; : > logs/tc_w1.err; : > logs/tc_w2.err
pids=()
for i in 0 1 2; do worker $i & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done
kill $smi 2>/dev/null
note "workers done: rows=$(cat data/rollbacks_tc_w[0-9].jsonl 2>/dev/null | wc -l), claims=$(ls data/queue_tc | wc -l)"

uv run --no-sync python -m brickrl.build_pairs --rollbacks data/rollbacks_pilot_tol_[0-9].jsonl data/rollbacks_tc_w[0-9].jsonl \
  --out_dir data/pairs_tc --m 1 5 20 --max_tokens 6144 > $R/build_pairs.log 2>&1
note "build_pairs exit=$? -> data/pairs_tc ($(wc -l < data/pairs_tc/triples.jsonl 2>/dev/null) triples)"

# pair_quality --tols 1e-6: 4 chunks in parallel, merged (triples are independent, so the merged numbers equal one run's)
C=$R/gate1_chunks; rm -rf $C; mkdir -p $C
split -n l/4 -d --additional-suffix=.jsonl data/pairs_tc/triples.jsonl $C/part_
qp=()
for f in $C/part_*.jsonl; do
  uv run --no-sync python -m brickrl.pair_quality --triples $f --m 1 5 20 --tols 1e-6 --out ${f%.jsonl}_gate1.json > ${f%.jsonl}.log 2>&1 &
  qp+=($!)
done
for p in "${qp[@]}"; do wait $p; done
uv run --no-sync python runs/gates_pilot/scripts/f_gate1_merge.py $C/part_*_gate1.json --out $R/gate1.json > $R/gate1_merge.log 2>&1
note "pair_quality (merged) exit=$? -> $R/gate1.json"

uv run --no-sync python runs/gates_pilot/scripts/c_pilot_stats.py data/rollbacks_tc_w[0-9].jsonl --logs logs --log_prefix tc_w \
  --out $R/harvest_stats.json > $R/harvest_stats.log 2>&1
note "stats exit=$? -> $R/harvest_stats.json; ALL DONE, machine left idle for auto-stop"
date -u +%FT%TZ > $R/ALL_DONE
