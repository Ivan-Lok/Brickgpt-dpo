#!/bin/bash
# Final run, parts B–D, v3 (2026-11-29 ~00:16 UTC). The coordinator said at 00:12 UTC to skip the seq eval
# (seq ≡ prefix under DPO without NLL); see the notes below.
# - v2 (final_eval.sh) did the training wait, the logp table (runs/final/train_logp.json) and the 4 fp32 merges
#   (runs/final/models/). It was stopped ~4 min into the SFT eval. Its partial SFT generations were removed, so SFT runs clean,
#   and its SFT shard logs were renamed logs/aborted_v2_*.
# - Steps: eval on the 131 table+chair prompts (run_baseline --setting rs = rejection sampling, ROLLBACK OFF, seed 42,
#   3 shards) for sft, local_m5, shuffled, prefix
#   -> per_sample.jsonl
#   -> brickrl.classify_failures (SFT in the foreground, the others in the background with --baseline sft/failures.json)
#   -> final_summary.py -> ALL_DONE. Then the box idles, so auto-stop fires.
export PATH=$HOME/.local/bin:$PATH GRB_LICENSE_FILE=$HOME/gurobi.lic HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
M=AvaLovelace/BrickGPT
CUT=119   # GT median brick count of the 131 eval prompts (runs/final/data/gt_size_stats.json)
cd ~/brickgpt-project || exit 1
F=runs/final; D=$F/data; L=$F/logs; S=$F/scripts
note() { echo "$(date -u +%FT%TZ) $*" >> $F/status.txt; }
fail() { note "FAILED: $*"; date -u +%FT%TZ > $F/FAILED; date -u +%FT%TZ > $F/ALL_DONE; exit 1; }
classify() {   # $1 = model name; SFT has no baseline
  local name=$1 extra=()
  [ "$name" != sft ] && extra=(--baseline $F/sft/failures.json)
  uv run --no-sync python -m brickrl.classify_failures --run $F/$name --gurobi --tols 0 1e-6 --cutoff $CUT \
    --out $F/$name/failures.json "${extra[@]}" > $L/classify_$name.log 2>&1
  note "classify $name exit=$?"
}
NOTES=(
  "seq ≡ prefix under DPO without NLL; seq eval skipped (coordinator, 2026-11-29 00:12 UTC). With a shared prefix P, log π(P+s|x) = log π(P|x) + log π(s|x,P). The P term is the same for chosen and rejected, so it cancels in the DPO margin. Without an NLL term the seq and prefix losses and gradients are therefore identical up to numerics."
  "Evidence. Last-epoch train loss: prefix 0.4172 vs seq 0.4184. Acc: 0.846 vs 0.846. Margin: 1.279 vs 1.274. Merged-weight max |diff|, prefix vs seq: 2.9e-5 (layer-0 q_proj) and 2.1e-5 (layer-15 v_proj); local_m5 vs prefix: 4.3e-4 / 5.3e-4. Non-LoRA weights (k_proj, mlp) are bit-identical. The seq model is trained and merged on EC2 (runs/final/train/seq, runs/final/models/seq) but not evaluated."
)
note "final_eval v3 started: sft, local_m5, shuffled, prefix (seq eval skipped, coordinator 00:12 UTC)"
cls_pids=()
for spec in sft:$M local_m5:$F/models/local_m5 shuffled:$F/models/shuffled prefix:$F/models/prefix; do
  name=${spec%%:*}; model=${spec#*:}; R=$F/$name
  note "eval $name: start"
  for attempt in 1 2 3; do
    pids=()
    for i in 0 1 2; do
      uv run --no-sync python -m brickrl.run_baseline --setting rs --eval $D/eval_tablechair.json --out $R --model $model --seed 42 --shard $i --num_shards 3 >> $L/eval_${name}_s$i.log 2>&1 &
      pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
    n=$(ls $R/generations 2>/dev/null | wc -l)
    note "eval $name attempt $attempt: rc=$rc, $n/131 builds"
    [ "$n" -ge 131 ] && break
    sleep 30
  done
  [ "$(ls $R/generations | wc -l)" -ge 131 ] || note "eval $name INCOMPLETE ($(ls $R/generations | wc -l)/131), continuing"
  uv run --no-sync python $S/make_per_sample.py --run $R --eval $D/eval_tablechair.json >> $L/per_sample.log 2>&1
  if [ "$name" = sft ]; then
    classify sft                      # foreground: every other model is paired against sft/failures.json
    [ -f $F/sft/failures.json ] || fail "classify sft (see $L/classify_sft.log)"
  else
    classify $name &
    cls_pids+=($!)
  fi
  note "eval $name: done"
done
for p in "${cls_pids[@]}"; do wait $p; done
uv run --no-sync python $S/final_summary.py --root $F --models sft local_m5 shuffled prefix --notes "${NOTES[@]}" > $L/summary.log 2>&1 || fail "summary"
note "summary written -> $F/summary.json, $F/summary_table.md. ALL DONE, machine left idle for auto-stop"
date -u +%FT%TZ > $F/ALL_DONE
