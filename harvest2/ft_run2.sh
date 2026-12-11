#!/bin/bash
# Fresh test full run (pre-reg notes/STATE.md, Fable 3 03:00Z/03:01Z). Usage: ft_run.sh <box> <sampler fast|up> name=model_dir ...
# Each model sampled ONCE per set (fresh_test_200, fresh_cat), rs, seed 42, rollback off, 3 shards; resumable per object (crash -> continue
# from breakpoint, logged); Gurobi classify tol 0 and 1e-6. No summaries printed here (no partial numbers). AI-generated (Claude Controller) 2026-12-03.
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1 PYTHONPATH=src
cd ~/brickgpt-project; B=$1; SMP=$2; shift 2; F=runs/fresh; mkdir -p $F; Q=$F/status_$B.txt; HR=runs/harvest_r2
S3=s3://brickgpt-results-collector/$B/fs/home/ubuntu/brickgpt-project
st(){ echo "$(date -u +%FT%TZ) [fresh $B] $*" | tee -a $Q; }
MOD=brickrl.run_baseline_fast; XF=--fast; [ "$SMP" = up ] && { MOD=brickrl.run_baseline; XF=""; }
# stop harvest on this box (Ivan's decision required before launch)
touch $HR/CANCEL_$B; for k in $(seq 1 8); do pgrep -f "[r]ollback_logger.*pool_r2_$B" > /dev/null || break; sleep 15; done
pgrep -f "[r]ollback_logger.*pool_r2_$B" > /dev/null && { pkill -f "[r]ollback_logger.*pool_r2_$B"; st "harvest loggers killed after 2 min grace"; }
st "harvest stopped; GPU free; sampler=$SMP module=$MOD"
for nm in "$@"; do N=${nm%%=*}; M=$(readlink -f ${nm#*=})
  for S in ${SETS:-fresh_test_200 fresh_cat}; do E=data/${S}_eval.json; O=$F/$S/$N; mkdir -p $O/logs
    [ -f $O/EVAL_DONE ] && { st "$S/$N already done, skip"; continue; }
    python3 -c "import json,hashlib,socket,os;w='$M/model.safetensors';json.dump(dict(model='$M',weights_sha256=hashlib.sha256(open(w,'rb').read()).hexdigest() if os.path.exists(w) else 'HF:$M',eval='$E',eval_sha256=hashlib.sha256(open('$E','rb').read()).hexdigest(),sampler='$SMP',module='$MOD',setting='rs rollback off',seed=42,num_shards=3,host=socket.gethostname()),open('$O/meta.json','w'),indent=1)"
    n0=$(ls $O/generations 2>/dev/null | wc -l); st "$S/$N gen start (resume from $n0 existing)"; t0=$(date +%s)
    for a in 1 2 3; do
      for i in 0 1 2; do uv run --no-sync python -m $MOD $XF --setting rs --eval $E --out $O --model $M --seed 42 --shard $i --num_shards 3 >> $O/logs/gen_s$i.log 2>&1 & done; wait
      n=$(ls $O/generations | wc -l); tot=$(python3 -c "import json;print(len(json.load(open('$E'))))"); [ $n -ge $tot ] && break; st "$S/$N incomplete $n/$tot after attempt $a -> resume"
    done; st "$S/$N gen done $n/$tot wall_s=$(( $(date +%s) - t0 ))"
    ( nice uv run --no-sync python -m brickrl.classify_failures --run $O --gurobi --tols 0 1e-6 --cutoff 119 --out $O/failures.json > $O/logs/classify.log 2>&1; st "$S/$N classify rc=$?"
      aws s3 sync $O $S3/$O --only-show-errors; touch $O/EVAL_DONE; st "$S/$N EVAL_DONE" ) &
  done
done; wait; st "ALL DONE ($*)"
aws s3 sync $F $S3/$F --only-show-errors
