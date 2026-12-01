#!/usr/bin/env bash
# Run a job, optionally copy results to S3, then STOP the instance (even if the job fails).
# (AI-generated boilerplate, see AI_USE_LOG.md)
#
# Usage (inside tmux):
#   bash scripts/run_then_stop.sh uv run python -m brickrl.train_dpo --pairs data/pairs_local_m5.jsonl --out runs/dpo_local_m5
#   S3_DST=s3://my-bucket/brickgpt NO_STOP=1 bash scripts/run_then_stop.sh <cmd...>   # test: sync but don't stop
#
# Env:
#   S3_DST   if set, `aws s3 sync runs/ data/ logs/` there before stopping (instance needs an IAM role with S3 write)
#   NO_STOP  =1 skips the shutdown (for testing this wrapper)
#   GRACE_S  seconds to wait before shutdown so you can Ctrl-C (default 60)
set -uo pipefail
[ $# -gt 0 ] || { echo "usage: $0 <command...>"; exit 1; }

mkdir -p logs
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/run_${TS}.log"
echo "[run_then_stop] $(date '+%F %T') start: $*" | tee "$OUT"
START=$(date +%s)
"$@" 2>&1 | tee -a "$OUT"
RC=${PIPESTATUS[0]}
echo "[run_then_stop] $(date '+%F %T') exit=$RC after $(( ($(date +%s) - START) / 60 )) min" | tee -a "$OUT"

if [ -n "${S3_DST:-}" ]; then
  for d in runs data logs; do
    [ -d "$d" ] && aws s3 sync "$d" "$S3_DST/$d" --only-show-errors && echo "[run_then_stop] synced $d -> $S3_DST/$d"
  done
fi

if [ "${NO_STOP:-0}" = 1 ]; then echo "[run_then_stop] NO_STOP=1, leaving instance on"; exit "$RC"; fi
G=${GRACE_S:-60}
echo "[run_then_stop] stopping instance in ${G}s (Ctrl-C to cancel)"; sleep "$G"
sync; sudo shutdown -h now
