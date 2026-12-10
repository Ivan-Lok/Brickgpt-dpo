#!/bin/bash
# West one-shot FVB batch with a cross-box guard (AI-generated, Claude cloud Controller, 2026-12-01; Fable 2 12:26Z).
# usage: west_batch.sh bNN [guard]   guard = first re-sample 2 East b03 sample ids, require brick-for-brick match.
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1
cd ~/brickgpt-project; mkdir -p fvb_full; b=$1; MODEL=runs/final/models/prefix
S3=s3://brickgpt-results-collector/west/fs/home/ubuntu/brickgpt-project
log(){ echo "$(date -u +%FT%TZ) $*"; echo "$(date -u +%FT%TZ) [fvb_full_west] $*" >> runs/guard_harvest/status.txt; }
H2PAT="harvest2/h2ep2/samp""les_"
harvest_on(){ [ -n "$(ps -eo args | grep -F "$H2PAT" | grep -v grep)" ]; }
start_harvest(){ harvest_on && return; tmux kill-session -t h2n1_west 2>/dev/null
  tmux new-session -d -s h2n1_west "( FAST=1 bash harvest2/h2_run.sh h2ep2 $MODEL 1/2 4 1 ) >> \$HOME/nightwatch/jobs/h2n1.log 2>&1"; log "harvest h2ep2 1/2 N=1 restarted"; }
stop_harvest(){ tmux kill-session -t h2n1_west 2>/dev/null
  for p in $(ps -eo pid,args | grep -F "$H2PAT" | grep -v grep | awk '{print $1}'); do kill $p 2>/dev/null; done
  for i in $(seq 1 30); do harvest_on || break; sleep 2; done
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 5; done; log "harvest paused"; }
stop_harvest
if [ "$2" = guard ]; then
  for t in chairs tables; do ex=""; [ $t = tables ] && ex="--height_over 99"
    POOL=fvb_full/guard/guard_${t}_pool.jsonl FAST=1 EXTRA_ARGS="$ex" bash harvest2/h2_run.sh guard_b03_${t}_west $MODEL 0/1 1 1 > fvb_full/guard/run_$t.log 2>&1
  done
  python3 - > fvb_full/guard/RESULT.txt <<'PY'
import json, glob
ok = True
for t in ("chairs", "tables"):
    e = json.load(open(f"fvb_full/guard/guard_{t}_east.json"))
    w = [json.loads(l) for f in glob.glob(f"harvest2/guard_b03_{t}_west/samples_*.jsonl") for l in open(f)]
    w = next((r for r in w if r["sample_id"] == e["sample_id"]), None)
    same = w is not None and w["continuation_txt"] == e["cont"] and w["seed"] == e["seed"]
    ok &= same
    print(t, e["sample_id"], "MATCH" if same else "DIFF", "east_n", e["n_new"], "west_n", w and w.get("n_new"), "stop", e["stop"], w and w["stop_reason"])
print("PASS" if ok else "FAIL")
PY
  cat fvb_full/guard/RESULT.txt; aws s3 sync fvb_full/guard $S3/fvb_full/guard --only-show-errors
  if ! tail -1 fvb_full/guard/RESULT.txt | grep -q PASS; then log "guard FAIL: West stays on harvest"; start_harvest; exit 1; fi
  log "guard PASS"
fi
for t in chairs tables; do f=fvb_full/inbox/fvb_full_${b}_$t.jsonl; [ -f $f ] || continue
  nice -n 5 env PYTHONPATH=src uv run --no-sync python harvest2/fvb_check.py $f fvb_full/${b}_${t}_prefix_check.jsonl > fvb_full/${b}_${t}_check.log 2>&1
  python3 harvest2/fvb_clean.py $f fvb_full/${b}_${t}_prefix_check.jsonl fvb_full/${b}_${t}_clean.jsonl fvb_full/${b}_${t}_dropped.json
done; touch fvb_full/${b}_CHECKED; log "$b prefix check done"
t0=$(date +%s); log "$b sampling start"
[ -s fvb_full/${b}_chairs_clean.jsonl ] && POOL=fvb_full/${b}_chairs_clean.jsonl FAST=1 bash harvest2/h2_run.sh fvb_full_${b}_chairs $MODEL 0/1 2 4 &
[ -s fvb_full/${b}_tables_clean.jsonl ] && POOL=fvb_full/${b}_tables_clean.jsonl FAST=1 EXTRA_ARGS="--height_over 99" bash harvest2/h2_run.sh fvb_full_${b}_tables $MODEL 0/1 2 4 &
wait; w=$(( $(date +%s) - t0 ))
python3 harvest2/fvb_batch_stats.py $b $w
for t in chairs tables; do [ -d harvest2/fvb_full_${b}_$t ] && aws s3 sync harvest2/fvb_full_${b}_$t $S3/harvest2/fvb_full_${b}_$t --only-show-errors; done
aws s3 sync fvb_full $S3/fvb_full --only-show-errors --exclude "inbox/*"
date -u +%FT%TZ > fvb_full/${b}_DONE; aws s3 cp fvb_full/${b}_DONE $S3/fvb_full/${b}_DONE --only-show-errors
log "$b DONE wall_s=$w"; start_harvest
