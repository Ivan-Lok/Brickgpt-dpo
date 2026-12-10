#!/bin/bash
# dev2 screening eval (Fable 2 23:56Z on Ivan): eval data/dev2_130_eval.json, REF runs/fvb_eval/dev2_ep2 (upstream), out runs/fvb_eval/dev2_<NAME>.
# Gen with fast sampler if NAME in runs/fvb_eval/fast_check/USE_FAST (else upstream); post (classify, per_sample, drift, densguard_dev2, S3, EVAL_DONE)
# in background (nice); no render (dev2 renders not supported by render_all). AI-generated (Claude Controller) 2026-12-01.
# usage: dev2_eval_v2.sh <name> <merged model dir> [all|post]
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1 PYTHONPATH=src
cd ~/brickgpt-project
BN=$1; MODEL=$2; MODE=${3:-all}; NAME=dev2_$BN; SH="0 1 2"; NS=3
F=runs/final; S=$F/scripts; OUT=runs/fvb_eval/$NAME; L=$OUT/logs; mkdir -p $L
EVALF=data/dev2_130_eval.json; REF=runs/fvb_eval/dev2_ep2; CUT=119; CAP=2000
S3=s3://brickgpt-results-collector/$(hostname | grep -q 76-207 && echo east || echo west)/fs/home/ubuntu/brickgpt-project
st(){ echo "$(date -u +%FT%TZ) [$NAME] $*" | tee -a $OUT/status.txt; }
MODULE=brickrl.run_baseline; XF=""; SAMPLER="upstream run_baseline rs"
if grep -qx "$BN" runs/fvb_eval/fast_check/USE_FAST 2>/dev/null; then MODULE=brickrl.run_baseline_fast; XF=--fast; SAMPLER="fast_fp32 run_baseline_fast rs (screening; re-run upstream if candidate)"; fi
if [ $MODE = all ]; then
  [ -f $MODEL/config.json ] || { st "not a merged model dir: $MODEL"; exit 2; }
  python3 -c "import json,hashlib,socket;json.dump(dict(model='$MODEL',eval='$EVALF',ref='$REF',weights_sha256=hashlib.sha256(open('$MODEL/model.safetensors','rb').read()).hexdigest(),sampler='$SAMPLER',seed=42,shards='$SH',num_shards=$NS,host=socket.gethostname()),open('$OUT/meta_'+socket.gethostname()+'.json','w'),indent=1)"
  st "gen start sampler=$SAMPLER"; t0=$(date +%s)
  for i in $SH; do
    uv run --no-sync python -m $MODULE $XF --setting rs --eval $EVALF --out $OUT --model $MODEL --seed 42 --shard $i --num_shards $NS > $L/gen_s$i.log 2>&1 &
  done; wait; st "gen done wall_s=$(( $(date +%s) - t0 ))"
  aws s3 sync $OUT $S3/$OUT --only-show-errors
  st "post -> background"; setsid nohup nice -n 10 bash harvest2/dev2_eval_v2.sh "$BN" "$MODEL" post > $L/post_bg.log 2>&1 < /dev/null &
  exit 0
fi
n=$(python3 -c "import json;print(len(json.load(open('$OUT/generated_dataset.json'))))" 2>/dev/null)
[ "$n" = 130 ] || { st "generated_dataset has $n/130"; exit 3; }
uv run --no-sync python -m brickrl.classify_failures --run $OUT --gurobi --tols 0 1e-6 --cutoff $CUT --out $OUT/failures.json --baseline $REF/failures.json > $L/classify.log 2>&1; st "classify rc=$?"
uv run --no-sync python $S/make_per_sample.py --run $OUT --eval $EVALF > $L/per_sample.log 2>&1
uv run --no-sync python harvest2/dev131_drift.py $OUT $EVALF $OUT/drift.json --cap $CAP > $L/drift.log 2>&1
EVALF=$EVALF uv run --no-sync python harvest2/densguard_dev2.py $OUT $REF > $L/densguard_dev2.log 2>&1; st "densguard_dev2 rc=$?"
aws s3 sync $OUT $S3/$OUT --only-show-errors; touch $OUT/EVAL_DONE; st "EVAL_DONE (S3 $S3/$OUT)"
