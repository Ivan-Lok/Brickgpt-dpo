#!/bin/bash
# Streaming render + CLIP for best-of-N samples (AI-generated, Claude, 2026-11-30). Runs on East (render env).
#   usage: bash bon/bon_clip_stream.sh <tag> <s3 prefix with other-box samples | - for this box only>
# Every ~3 min: pull West's samples_*.jsonl from S3, prep (stable samples only), render new PNGs (1 job, only when
# >= 4.5 GB GPU memory is free, so it can run beside an eval), score CLIP/DINO for everything rendered so far.
# Stops after a pass that sees West's DONE marker and has nothing left to render.
cd ~/brickgpt-project || exit 1
source ~/render_deps/render_env.sh || exit 1
tag=$1; S3=$2; D=bon/$tag; mkdir -p $D/logs; L=$D/logs/clip_stream.log
FAST="--device CUDA --samples 64 --denoiser OPENIMAGEDENOISE"
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
while true; do
  if [ "$S3" = "-" ]; then          # local mode: this box's own samples, never pull (would overwrite growing files)
    done_w=0; ls $D/${DONE_GLOB:-DONE_*} >/dev/null 2>&1 && done_w=1
  else
    done_w=0; aws s3 ls $S3/ | grep -q DONE_ && done_w=1
    aws s3 cp $S3/ $D/ --recursive --exclude 'DONE_*' --only-show-errors
  fi
  python bon/bon_clip.py prep --tag $tag >> $L 2>&1
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  if [ "$free" -lt 4500 ]; then log "GPU free ${free} MiB < 4500: wait"; sleep 60; continue; fi
  before=$(ls $D/renders/bon/*.png $D/renders/gt/*.png 2>/dev/null | wc -l)
  python clip_eval/render_all.py --eval $D/clipsrc/gt_rows.json --only gt --out $D/renders --jobs 1 $FAST >> $L 2>&1
  python clip_eval/render_all.py --eval $D/clipsrc/rows.json --only bon --add bon=$D/clipsrc --out $D/renders --jobs 1 $FAST >> $L 2>&1
  after=$(ls $D/renders/bon/*.png $D/renders/gt/*.png 2>/dev/null | wc -l)
  python bon/bon_clip.py score --tag $tag >> $L 2>&1
  aws s3 cp $D/clip.jsonl s3://$BRICKGPT_BUCKET/bon/$tag/clip_$(hostname).jsonl --only-show-errors
  aws s3 cp $D/gt_clip.jsonl s3://$BRICKGPT_BUCKET/bon/$tag/gt_clip_$(hostname).jsonl --only-show-errors
  log "pass: renders $before -> $after, west_done=$done_w"
  if [ $done_w = 1 ] && [ $after = $before ]; then date -u +%FT%TZ > $D/CLIP_DONE_stream${DONE_GLOB:+_full}; log "finished"; break; fi
  [ $after = $before ] && sleep 180
done
