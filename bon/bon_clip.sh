#!/bin/bash
# Render + CLIP/DINO every best-of-N sample of one box (AI-generated, Claude, 2026-11-30).
#   usage: bash bon/bon_clip.sh <tag> [jobs=2]      (run after this box's bon_run.sh; resumable, PNGs are kept)
# Same fast render settings as the 131-prompt CLIP eval (render_guarded_v2.sh FAST). Marker bon/<tag>/CLIP_DONE_<host>.
cd ~/brickgpt-project || exit 1
source ~/render_deps/render_env.sh || exit 1
tag=$1; J=${2:-2}; D=bon/$tag; h=$(hostname)
FAST="--device CUDA --samples 64 --denoiser OPENIMAGEDENOISE"
echo "$(date -u +%FT%TZ) clip start" >> $D/status.txt
python bon/bon_clip.py prep --tag $tag >> $D/logs/clip_$h.log 2>&1 || exit 1
python clip_eval/render_all.py --eval $D/clipsrc/gt_rows.json --only gt --out $D/renders --jobs $J $FAST >> $D/logs/clip_$h.log 2>&1
python clip_eval/render_all.py --eval $D/clipsrc/rows.json --only bon --add bon=$D/clipsrc --out $D/renders --jobs $J $FAST >> $D/logs/clip_$h.log 2>&1
python bon/bon_clip.py score --tag $tag >> $D/logs/clip_$h.log 2>&1 && date -u +%FT%TZ > $D/CLIP_DONE_$h
echo "$(date -u +%FT%TZ) clip end rc=$?" >> $D/status.txt
