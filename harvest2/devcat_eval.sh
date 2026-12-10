#!/bin/bash
# devcat eval (Fable 2 04:16Z): data/devcat_eval.json (201 non-chair/table TEST prompts), run_baseline_fast --fast --setting rs
# (rollback OFF = max_regenerations 0, single pass, seed 42 per-caption set_seed, same as dev131), 4 shards, no REF; post: classify,
# per_sample, drift, devcat_sum; renders deferred. Out runs/devcat/<NAME>. AI-generated (Claude Controller) 2026-12-02.
# usage: bash harvest2/devcat_eval.sh <name> <merged_model_dir> [ref_name]
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1 PYTHONPATH=src
cd ~/brickgpt-project
NAME=$1; MODEL=$2; REFN=$3; EVALF=data/devcat_eval.json; OUT=runs/devcat/$NAME; L=$OUT/logs; mkdir -p $L; NS=${NS:-3}
S3=s3://brickgpt-results-collector/$(hostname | grep -q 76-207 && echo east || echo west)/fs/home/ubuntu/brickgpt-project
st(){ echo "$(date -u +%FT%TZ) [devcat $NAME] $*" | tee -a $OUT/status.txt; }
[ -f $MODEL/config.json ] || { st "not a merged model dir: $MODEL"; exit 2; }
python3 -c "import json,hashlib,socket;json.dump(dict(model='$MODEL',weights_sha256=hashlib.sha256(open('$MODEL/model.safetensors','rb').read()).hexdigest(),eval='$EVALF',eval_sha256=hashlib.sha256(open('$EVALF','rb').read()).hexdigest(),sampler='fast_fp32 run_baseline_fast rs (rollback off)',seed=42,num_shards=$NS,host=socket.gethostname()),open('$OUT/meta.json','w'),indent=1)"
st "gen start ($NS shards, fast_fp32)"; t0=$(date +%s)
for i in $(seq 0 $((NS-1))); do
  uv run --no-sync python -m brickrl.run_baseline_fast --fast --setting rs --eval $EVALF --out $OUT --model $MODEL --seed 42 --shard $i --num_shards $NS > $L/gen_s$i.log 2>&1 &
done; wait; st "gen done wall_s=$(( $(date +%s) - t0 ))"
( n=$(python3 -c "import json;print(len(json.load(open('$OUT/generated_dataset.json'))))" 2>/dev/null); st "generated $n/201"
  nice uv run --no-sync python -m brickrl.classify_failures --run $OUT --gurobi --tols 0 1e-6 --cutoff 119 --out $OUT/failures.json > $L/classify.log 2>&1; st "classify rc=$?"
  nice uv run --no-sync python runs/final/scripts/make_per_sample.py --run $OUT --eval $EVALF > $L/per_sample.log 2>&1; st "per_sample rc=$?"
  nice uv run --no-sync python harvest2/dev131_drift.py $OUT $EVALF $OUT/drift.json --cap 2000 > $L/drift.log 2>&1; st "drift rc=$?"
  nice uv run --no-sync python harvest2/devcat_sum.py $OUT ${REFN:+runs/devcat/$REFN} > $OUT/devcat_summary.txt 2>$L/devcat_sum.err; st "devcat_sum rc=$?"
  echo "devcat_$NAME $OUT" >> runs/render_queue.txt
  aws s3 sync $OUT $S3/$OUT --only-show-errors; touch $OUT/EVAL_DONE; st "EVAL_DONE (S3 $S3/$OUT)" ) &
