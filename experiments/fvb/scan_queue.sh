#!/bin/bash
# Prefix-scan one FVB batch and queue it for sampling (AI-generated, Claude cloud Controller, 2026-12-01; Fable 2 standing GO 10:48Z).
# usage: scan_queue.sh bNN   (waits for fvb_full/bNN_CHECKED; inputs: fvb_scan/in/fvb_scan_bNN_candidates.jsonl if present + dropped-prefix sources)
export PATH=$HOME/.local/bin:$PATH GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONPATH=src NPROC=2
cd ~/brickgpt-project; b=$1; S3=s3://brickgpt-results-collector/east/fs/home/ubuntu/brickgpt-project
while [ ! -f fvb_full/${b}_CHECKED ]; do sleep 30; done
aws s3 sync s3://brickgpt-results-collector/west/fs/home/ubuntu/brickgpt-project/harvest2/h2ep2/ fvb_scan/west_h2ep2/ --exclude "*" --include "samples_*.jsonl" --only-show-errors
python3 harvest2/fvb_scan_prep.py $b fvb_scan/in/fvb_scan_${b}_dropped_src.jsonl
IN="fvb_scan/in/fvb_scan_${b}_dropped_src.jsonl"; [ -f fvb_scan/in/fvb_scan_${b}_candidates.jsonl ] && IN="fvb_scan/in/fvb_scan_${b}_candidates.jsonl $IN"
nice -n 10 uv run --no-sync python harvest2/fvb_scan.py $b fvb_scan/fvb_scan_$b $IN > fvb_scan/$b.log 2>&1
mkdir -p fvb_scan/queue; for t in chairs tables; do [ -s fvb_scan/fvb_scan_${b}_$t.jsonl ] && cp fvb_scan/fvb_scan_${b}_$t.jsonl fvb_scan/queue/; done
touch fvb_scan/${b}_SCANDONE; aws s3 sync fvb_scan $S3/fvb_scan --only-show-errors --exclude "west_h2ep2/*"
echo "$(date -u +%FT%TZ) [fvb_scan] $b scanned and queued" >> runs/guard_harvest/status.txt
