#!/usr/bin/env bash
# Idle auto-shutdown for the g5.2xlarge. (AI-generated boilerplate, see AI_USE_LOG.md)
#
# Every minute (cron) it checks: GPU util, CPU load, keep-alive file.
# If GPU AND CPU are both idle for IDLE_MIN minutes in a row -> `shutdown -h now`.
# On an EBS-backed EC2 instance, OS shutdown = STOP (not terminate) by default,
# so disk + data survive; you only pay EBS (~$8/month for 100 GB gp3).
#
# Why also CPU: Gurobi stability labelling is CPU-only (GPU ~0%). GPU-only detection
# would kill a labelling job. CPU check uses the 5-min load average.
#
# Usage (on the instance):
#   sudo bash scripts/auto_shutdown.sh install     # cron every minute, default 30 min idle
#   sudo IDLE_MIN=45 bash scripts/auto_shutdown.sh install
#   bash scripts/auto_shutdown.sh status           # what it sees right now + idle counter
#   bash scripts/auto_shutdown.sh test             # dry run: 1-min threshold, never shuts down
#   touch ~/KEEP_ALIVE                             # pause auto-shutdown for KEEP_ALIVE_H hours
#   rm ~/KEEP_ALIVE                                # resume
#   sudo bash scripts/auto_shutdown.sh uninstall
set -euo pipefail

IDLE_MIN="${IDLE_MIN:-30}"            # minutes of continuous idle before shutdown
GPU_UTIL_MAX="${GPU_UTIL_MAX:-5}"     # % ; above this the GPU counts as busy
LOAD_MAX="${LOAD_MAX:-0.5}"           # 5-min loadavg; 1 busy thread ~1.0, idle box ~0.0-0.1
KEEP_ALIVE_H="${KEEP_ALIVE_H:-3}"     # a KEEP_ALIVE file younger than this pauses shutdown
WARN_MIN="${WARN_MIN:-5}"             # broadcast a warning this many minutes before shutdown
DRY_RUN="${DRY_RUN:-0}"
STATE="${STATE:-/var/tmp/auto_shutdown.idle_min}"
LOG="${LOG:-/var/log/auto_shutdown.log}"
USER_HOME="${USER_HOME:-/home/ubuntu}"
KEEP_FILES=("$USER_HOME/KEEP_ALIVE" "/tmp/KEEP_ALIVE")
SELF="/usr/local/bin/auto_shutdown.sh"
CRON="/etc/cron.d/auto_shutdown"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" 2>/dev/null || echo "$(date '+%F %T') $*"; }

gpu_util() {  # max util over all GPUs, 0 if no nvidia-smi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
      | sort -n | tail -1 | tr -d ' ' || echo 0
  else
    echo 0
  fi
}
load5() { awk '{print $2}' /proc/loadavg; }

keep_alive_active() {
  local f now
  now=$(date +%s)
  for f in "${KEEP_FILES[@]}"; do
    if [ -e "$f" ] && [ $(( now - $(stat -c %Y "$f") )) -lt $(( KEEP_ALIVE_H * 3600 )) ]; then
      echo "$f"; return 0
    fi
  done
  return 1
}

is_idle() {  # prints reason, returns 0 if idle
  local g l ka
  g=$(gpu_util); [[ "$g" =~ ^[0-9]+$ ]] || g=0; l=$(load5)
  if ka=$(keep_alive_active); then echo "busy: keep-alive $ka (gpu=${g}% load5=$l)"; return 1; fi
  if [ "${g%.*}" -gt "$GPU_UTIL_MAX" ]; then echo "busy: gpu=${g}% load5=$l"; return 1; fi
  if awk -v l="$l" -v m="$LOAD_MAX" 'BEGIN{exit !(l>m)}'; then echo "busy: cpu load5=$l gpu=${g}%"; return 1; fi
  echo "idle: gpu=${g}% load5=$l"; return 0
}

check() {
  local n reason
  n=$(cat "$STATE" 2>/dev/null || echo 0)
  if reason=$(is_idle); then n=$((n + 1)); else n=0; fi
  echo "$n" > "$STATE"
  if [ "$n" -gt 0 ]; then log "$reason idle_for=${n}/${IDLE_MIN}min"; else echo "$reason"; fi
  if [ "$n" -eq $(( IDLE_MIN - WARN_MIN )) ] && [ "$DRY_RUN" = 0 ]; then
    wall "auto_shutdown: idle ${n} min, instance STOPS in ${WARN_MIN} min. 'touch ~/KEEP_ALIVE' to cancel." 2>/dev/null || true
  fi
  if [ "$n" -ge "$IDLE_MIN" ]; then
    if [ "$DRY_RUN" = 1 ]; then
      log "DRY_RUN: would shutdown now (idle ${n} min)"
    else
      log "SHUTDOWN: idle ${n} min >= ${IDLE_MIN}"
      echo 0 > "$STATE"
      sync; shutdown -h now
    fi
  fi
}

case "${1:-check}" in
  install)
    [ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
    install -m 755 "$0" "$SELF"
    cat > "$CRON" <<EOF
# auto_shutdown: stop the instance after ${IDLE_MIN} idle minutes (GPU<=${GPU_UTIL_MAX}% and load5<=${LOAD_MAX})
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
* * * * * root IDLE_MIN=${IDLE_MIN} GPU_UTIL_MAX=${GPU_UTIL_MAX} LOAD_MAX=${LOAD_MAX} KEEP_ALIVE_H=${KEEP_ALIVE_H} USER_HOME=${USER_HOME} ${SELF} check >/dev/null 2>&1
EOF
    chmod 644 "$CRON"; echo 0 > "$STATE"
    echo "installed: $CRON (idle ${IDLE_MIN} min). Log: $LOG"
    ;;
  uninstall)
    rm -f "$CRON" "$SELF" "$STATE"; echo "removed" ;;
  status)
    is_idle || true
    echo "idle counter: $(cat "$STATE" 2>/dev/null || echo 'n/a') / ${IDLE_MIN} min"
    [ -f "$CRON" ] && echo "cron: installed" || echo "cron: NOT installed"
    tail -n 5 "$LOG" 2>/dev/null || true
    ;;
  test)
    # Dry run with a private state file: 2 checks, 1-min threshold. Never shuts down.
    export DRY_RUN=1 IDLE_MIN=1 WARN_MIN=0 STATE="/tmp/auto_shutdown.test" LOG="/tmp/auto_shutdown.test.log"
    echo 0 > "$STATE"; rm -f "$LOG"; check; rm -f "$STATE" "$LOG"
    echo "(expect 'DRY_RUN: would shutdown' when nothing runs; 'busy: ...' while a job runs)"
    ;;
  check) check ;;
  *) echo "usage: $0 {install|uninstall|status|test|check}"; exit 1 ;;
esac
