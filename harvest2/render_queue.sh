#!/bin/bash
# drain deferred Cycles renders (runs/render_queue.txt; one "NAME OUTDIR" per line), nice, one at a time; marker runs/clip_eval/renders/<NAME>/.RENDERED. Controller 2026-12-01.
cd ~/brickgpt-project; S3=s3://brickgpt-results-collector/$(hostname | grep -q 76-207 && echo east || echo west)/fs/home/ubuntu/brickgpt-project
while true; do
  [ -f runs/render_queue.txt ] && while read -r N O; do
    [ -z "$N" ] && continue; [ -f runs/clip_eval/renders/$N/.RENDERED ] && continue
    ( source ~/render_deps/render_env.sh && nice -n 10 python clip_eval/render_all.py --add $N=$O --only $N --jobs 1 --device CUDA --samples 64 --denoiser OPENIMAGEDENOISE > $O/logs/render.log 2>&1 )
    rc=$?; echo "$(date -u +%FT%TZ) [$N] render rc=$? n=$(ls runs/clip_eval/renders/$N 2>/dev/null | wc -l)" >> $O/status.txt
    mkdir -p runs/clip_eval/renders/$N; touch runs/clip_eval/renders/$N/.RENDERED
    aws s3 sync runs/clip_eval/renders/$N $S3/runs/clip_eval/renders/$N --only-show-errors
  done < runs/render_queue.txt
  [ -f runs/render_queue.STOP ] && exit 0; sleep 120
done
