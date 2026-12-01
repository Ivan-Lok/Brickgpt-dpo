#!/bin/bash
# Streaming DSG scorer (AI-generated, Claude, 2026-12-01): every 8 min cascade pass (eos+stable), then low-priority full pass.
# Exits (so the owning session is re-invoked) when a new fvb_full_* DONE marker appears on S3 and a final pass is done.
cd /mnt/project-files/brickgpt-project/dsg || exit 1
seen=$(cat /tmp/h2_done_seen 2>/dev/null)
while true; do
  python3 -I h2_score.py --s3-all --cascade 2>&1 | grep -v '^[0-9]* /' | tail -2
  done_now=$(python3 -I - <<'P'
import boto3,os
s=boto3.client('s3');b=os.environ['BRICKGPT_BUCKET'];k=set()
for p in s.get_paginator('list_objects_v2').paginate(Bucket=b,Prefix='east/fs/home/ubuntu/brickgpt-project/harvest2/'):
    for o in p.get('Contents',[]):
        if 'fvb_full' in o['Key'] and ('DONE' in o['Key'].split('/')[-1]): k.add(o['Key'])
print(' '.join(sorted(k)))
P
)
  if [ "$done_now" != "$seen" ]; then
    python3 -I h2_score.py --s3-all --cascade 2>&1 | tail -1; python3 -I h2_score.py --s3-all 2>&1 | tail -1
    echo "$done_now" > /tmp/h2_done_seen; echo "NEW_DONE: $done_now"; exit 0
  fi
  sleep 480
  python3 -I h2_score.py --s3-all 2>&1 | grep -v '^[0-9]* /' | tail -1   # low-priority full pass (after cascade)
done
