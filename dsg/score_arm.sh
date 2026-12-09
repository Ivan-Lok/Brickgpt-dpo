#!/bin/bash
# usage: score_arm.sh <arm_name> <variant grid|both> <questions.json> <views_src>  (AI-generated, Claude, 2026-12-01)
#   grid : views_src = per_sample.jsonl (object_id, output brick text) -> views/ built here
#   both : views_src = dir /tmp/devroot/renders/<arm> already downloaded (png+ldr) -> views built from ldr
# Writes results/<arm>_<variant>_s0.jsonl (DeepSeek) and results/gemini/<arm>_<variant>_medium_s0.jsonl (Gemini); needs /tmp/ds_driver.py
set -e; A=$1; V=$2; Q=$3; S=$4; cd /mnt/project-files/brickgpt-project/dsg
mkdir -p /tmp/devroot/views/$A
if [ "$V" = grid ]; then python3 views_txt.py $S /tmp/devroot/views/$A; else python3 -I views.py $S /tmp/devroot/views/$A; fi
echo "views: $(ls /tmp/devroot/views/$A | grep -c grid)"
VARIANT=$V python3 -I /tmp/ds_driver.py $A results/${A}_${V}_s0.jsonl $PWD/$Q | tail -1
GEMINI_MEDIA_RES=medium python3 gemini.py $Q $A $V results/gemini/${A}_${V}_medium_s0.jsonl --model gemini-3.1-flash-lite --root /tmp/devroot | tail -1
