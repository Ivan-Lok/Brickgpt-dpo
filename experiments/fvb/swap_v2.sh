#!/bin/bash
# Swap FVB daemon v1 -> v2 at a safe point (AI-generated, Claude cloud Controller, 2026-12-01 10:52Z).
cd ~/brickgpt-project; touch fvb_full/STOP
while tmux has-session -t fvbfull_east 2>/dev/null; do sleep 20; done
rm -f fvb_full/STOP; mkdir -p fvb_scan/queue
tmux new-session -d -s fvbfull_east "bash harvest2/fvb_full_daemon_v2.sh >> \$HOME/nightwatch/jobs/fvb_full.log 2>&1"
echo "$(date -u +%FT%TZ) [fvb_full] daemon v2 started (scan queue)" >> runs/guard_harvest/status.txt
