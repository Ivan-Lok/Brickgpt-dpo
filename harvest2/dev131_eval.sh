#!/bin/bash
# dev131 eval for one model, paired with the stored ep2 run (AI-generated, Claude cloud Controller, 2026-12-01; Fable 2 spec). STAGED.
# Sampler = the one that produced runs/final/prefix (ep2): UPSTREAM brickrl.run_baseline --setting rs (max_brick_rejections 500,
# max_regenerations 0), seed 42 with per-caption transformers.set_seed, fp32 default load, NOT fast_sampler.
# v2 23:15Z (Fable 2 speed-up, safe items): mode "all" = gen, then post in BACKGROUND (nice; classify+per_sample+drift+densguard+S3+EVAL_DONE);
#   Cycles renders DEFERRED to runs/render_queue.txt (drained by render_queue.sh after the night's last gen). Fast sampler only if
#   runs/fvb_eval/fast_check/USE_FAST lists NAME (12/12 exact check passed; report-only checkpoints); sampler logged in meta + rows.
# usage: bash harvest2/dev131_eval.sh <name> <merged_model_dir> [all|gen|post] [shards "0 1 2"] [num_shards 3]
#   one box:   bash dev131_eval.sh NAME MODEL all                   (3 shards in parallel, then post)
#   two boxes: East: dev131_eval.sh NAME MODEL gen "0 1 2" 6 ; West: ... gen "3 4 5" 6 ; sync West out dir to East; East: ... post
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1 PYTHONPATH=src
cd ~/brickgpt-project
# v3 23:58Z (Fable 2 on Ivan): screening evals on dev2 instead of dev131 for names listed in runs/fvb_eval/USE_DEV2.
#   optional runs/fvb_eval/DEV2_PRE_<NAME> = "<name2> <model2>" lines run on dev2 first. Output runs/fvb_eval/dev2_<NAME>.
if grep -qx "$1" runs/fvb_eval/USE_DEV2 2>/dev/null; then
  [ -f runs/fvb_eval/DEV2_PRE_$1 ] && while read -r n2 m2; do [ -n "$n2" ] && bash harvest2/dev2_eval_v2.sh "$n2" "$m2"; done < runs/fvb_eval/DEV2_PRE_$1
  exec bash harvest2/dev2_eval_v2.sh "$1" "$2"
fi
NAME=$1; MODEL=$2; MODE=${3:-all}; SH=${4:-"0 1 2"}; NS=${5:-3}
F=runs/final; D=$F/data; S=$F/scripts; OUT=runs/fvb_eval/$NAME; L=$OUT/logs; mkdir -p $L
REF=$F/prefix; CUT=119; CAP=${CAP:-2000};  # upstream BrickGPTConfig.max_bricks default (run_baseline does not override)
 S3=s3://brickgpt-results-collector/$(hostname | grep -q 76-207 && echo east || echo west)/fs/home/ubuntu/brickgpt-project
st(){ echo "$(date -u +%FT%TZ) [$NAME] $*" | tee -a $OUT/status.txt; }
MODULE=brickrl.run_baseline; XF=""; SAMPLER="upstream run_baseline rs"
if grep -qx "$NAME" runs/fvb_eval/fast_check/USE_FAST 2>/dev/null; then MODULE=brickrl.run_baseline_fast; XF=--fast; SAMPLER="fast_fp32 run_baseline_fast rs (report-only; re-run upstream if candidate)"; fi
if [ $MODE = all ] || [ $MODE = gen ]; then
  [ -f $MODEL/config.json ] || { echo "not a merged model dir: $MODEL"; exit 2; }
  python3 -c "import json,hashlib,socket,sys;json.dump(dict(model='$MODEL',config_sha256=hashlib.sha256(open('$MODEL/config.json','rb').read()).hexdigest(),weights_sha256=hashlib.sha256(open('$MODEL/model.safetensors','rb').read()).hexdigest(),sampler='$SAMPLER',seed=42,shards='$SH',num_shards=$NS,host=socket.gethostname()),open('$OUT/meta_'+socket.gethostname()+'.json','w'),indent=1)"
  st "gen start shards=$SH/$NS sampler=$SAMPLER"; t0=$(date +%s)
  for i in $SH; do
    uv run --no-sync python -m $MODULE $XF --setting rs --eval $D/eval_tablechair.json --out $OUT --model $MODEL --seed 42 \
      --shard $i --num_shards $NS > $L/gen_s$i.log 2>&1 &
  done; wait; st "gen done wall_s=$(( $(date +%s) - t0 ))"
  aws s3 sync $OUT $S3/$OUT --only-show-errors
fi
if [ $MODE = all ]; then
  st "post -> background (pipelined)"; setsid nohup nice -n 10 bash harvest2/dev131_eval.sh "$NAME" "$MODEL" post > $L/post_bg.log 2>&1 < /dev/null &
  exit 0
fi
if [ $MODE = post ]; then
  n=$(python3 -c "import json;print(len(json.load(open('$OUT/generated_dataset.json'))))" 2>/dev/null)
  [ "$n" = 131 ] || { st "generated_dataset has $n/131: sync all shards first"; exit 3; }
  uv run --no-sync python -m brickrl.classify_failures --run $OUT --gurobi --tols 0 1e-6 --cutoff $CUT --out $OUT/failures.json \
    --baseline $REF/failures.json > $L/classify.log 2>&1; st "classify rc=$?"
  uv run --no-sync python $S/make_per_sample.py --run $OUT --eval $D/eval_tablechair.json > $L/per_sample.log 2>&1
  uv run --no-sync python harvest2/dev131_drift.py $OUT $D/eval_tablechair.json $OUT/drift.json ${CAP:+--cap $CAP} > $L/drift.log 2>&1
  uv run --no-sync python harvest2/dev131_drift.py $REF $D/eval_tablechair.json $OUT/drift_ep2_ref.json ${CAP:+--cap $CAP} > $L/drift_ref.log 2>&1
  st "drift done"
  uv run --no-sync python harvest2/rftnd_densguard.py $OUT > $L/densguard.log 2>&1; st "densguard rc=$?"
  echo "$NAME $OUT" >> runs/render_queue.txt; st "render deferred (runs/render_queue.txt)"
  aws s3 sync $OUT $S3/$OUT --only-show-errors
  touch $OUT/EVAL_DONE; st "EVAL_DONE (S3 $S3/$OUT; render deferred)"
fi
