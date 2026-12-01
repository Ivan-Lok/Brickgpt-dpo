#!/bin/bash
# ec2ctl.sh: fixed, validated actions on the two BrickGPT EC2 boxes (AI-generated, 2026-11-30; see AI_USE_LOG.md).
# Purpose: one narrow allow rule  "Bash(bash scripts/ec2ctl.sh:*)"  instead of broad "ssh …:*" rules, which auto mode drops.
# Run from ~/Desktop/Development/26F-10423. Every remote command is built HERE from validated arguments: the caller
# can never pass a free-form shell command.
#
#   bash scripts/ec2ctl.sh ip      east|west                      # public IP (aws describe, profile brickgpt)
#   bash scripts/ec2ctl.sh status  east|west                      # tmux sessions, GPU, last 15 status.txt lines
#   bash scripts/ec2ctl.sh tail    east|west REL/PATH [N]       # last N (default 40) lines of a file under ~/brickgpt-project
#   bash scripts/ec2ctl.sh kill    east|west TMUX-SESSION       # tmux kill-session -t =NAME (never 'harvest'/'keepalive')
#   bash scripts/ec2ctl.sh launch  east|west TMUX-SESSION [K=3] [EVAL_N=42] SCRIPT.SH [args...]
#                                   # script must be runs/guard_harvest/scripts/*.sh or sft_support/*.sh; args [A-Za-z0-9_./=-]
#   bash scripts/ec2ctl.sh hold    east|west                      # touch ~/nightwatch/HOLD
#   bash scripts/ec2ctl.sh unhold  east|west                      # rm -f ~/nightwatch/HOLD
#   bash scripts/ec2ctl.sh pull    east|west REMOTE_REL LOCAL_REL             # rsync box -> Mac, --ignore-existing
#   bash scripts/ec2ctl.sh push    east|west LOCAL_REL REMOTE_REL             # rsync Mac -> box, --ignore-existing
# Not here on purpose: rm of project files, instance stop/terminate (use the ec2-brickgpt-control skill), arbitrary commands.
set -euo pipefail
cd "$(dirname "$0")/.."            # = ~/Desktop/Development/26F-10423
die() { echo "ec2ctl: $*" >&2; exit 2; }
SAFE='^[A-Za-z0-9_./=-]+$'
NAME='^[A-Za-z0-9_-]+$'
REL='^[A-Za-z0-9_./-]+$'

box=${2:-}; act=${1:-}
case $box in
  east) ID=i-REDACTED; REG=us-east-1; KEY=keys/brickgpt.pem ;;
  west) ID=i-REDACTED; REG=us-west-2; KEY=keys/brickgpt-west2.pem ;;
  *) die "box must be east or west" ;;
esac
ip() { aws ec2 describe-instances --profile brickgpt --region $REG --instance-ids $ID \
         --query 'Reservations[0].Instances[0].PublicIpAddress' --output text; }
IP=$(ip); [[ $IP =~ ^[0-9.]+$ ]] || die "$box has no public IP (stopped?): $IP"
SSHO=(-F /dev/null -i $KEY -o IdentitiesOnly=yes -o IdentityAgent=none -o UserKnownHostsFile=keys/known_hosts
      -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o BatchMode=yes)
rsh() { ssh "${SSHO[@]}" ubuntu@$IP "$1"; }
relok() { [[ $1 =~ $REL && $1 != *..* && $1 != /* ]] || die "bad relative path: $1"; }
P='cd ~/brickgpt-project'

case $act in
  ip) echo "$IP" ;;
  status)
    rsh "$P; tmux ls 2>&1; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; \
         ls ~/nightwatch/HOLD 2>/dev/null && echo HOLD=on || echo HOLD=off; tail -n 15 runs/guard_harvest/status.txt" ;;
  tail)
    f=${3:-}; n=${4:-40}; relok "$f"; [[ $n =~ ^[0-9]+$ ]] || die "N must be a number"
    rsh "$P; tail -n $n -- '$f'" ;;
  kill)
    s=${3:-}; [[ $s =~ $NAME ]] || die "bad session name"
    [[ $s == harvest || $s == keepalive ]] && die "refusing to kill '$s' (keepalive)"
    rsh "tmux kill-session -t '=$s' && echo killed $s; sleep 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader" ;;
  launch)
    s=${3:-}; [[ $s =~ $NAME ]] || die "bad session name"; shift 3
    envs=(); while [[ ${1:-} =~ ^(K|EVAL_N|FB_LR|A_REF)=[A-Za-z0-9_./-]+$ ]]; do envs+=("$1"); shift; done
    sc=${1:-}; relok "$sc"; shift || true
    [[ $sc =~ ^(runs/guard_harvest/scripts|sft_support)/[A-Za-z0-9_]+\.sh$ ]] || die "script not allowed: $sc"
    for a in "$@"; do [[ $a =~ $SAFE ]] || die "bad arg: $a"; done
    cmd="${envs[*]:-} bash $sc $*"
    rsh "$P; test -f '$sc' || { echo 'no such script on box: $sc'; exit 3; }; tmux has-session -t '=$s' 2>/dev/null && { echo 'session $s exists'; exit 3; }; \
         tmux new -d -s '$s' '$cmd' && echo launched $s: $cmd" ;;
  hold)   rsh "mkdir -p ~/nightwatch && touch ~/nightwatch/HOLD && echo HOLD on" ;;
  unhold) rsh "rm -f ~/nightwatch/HOLD && echo HOLD off" ;;
  pull)
    r=${3:-}; l=${4:-}; relok "$r"; relok "$l"; mkdir -p "$(dirname "$l")"
    rsync -a --ignore-existing -e "ssh ${SSHO[*]}" "ubuntu@$IP:brickgpt-project/$r" "$l" && echo "pulled $r -> $l (no overwrite)" ;;
  push)
    l=${3:-}; r=${4:-}; relok "$l"; relok "$r"; [ -e "$l" ] || die "no local $l"
    rsync -a --ignore-existing -e "ssh ${SSHO[*]}" "$l" "ubuntu@$IP:brickgpt-project/$r" && echo "pushed $l -> $r (no overwrite)" ;;
  *) die "unknown action '$act' (ip|status|tail|kill|launch|hold|unhold|pull|push)" ;;
esac
