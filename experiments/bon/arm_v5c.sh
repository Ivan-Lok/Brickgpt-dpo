#!/bin/bash
# One pilot arm end to end (AI-generated, 2026-11-29). Steps:
#   train -> exact Δlogp by pair type (R2 gate for the DPO arms) -> held-out GT NLL (vs SFT) -> fp32 merge ->
#   eval (table+chair prompts, RS on / RB off, seed 42, no guard, K shards) -> classify_failures (Gurobi if licence) -> summary
# Anti-forgetting (replay brief, 22:13 UTC): kind sft trains 1 epoch with replay GT builds (50% of target tokens,
#   build_replay.py pool), lr ${SFT_LR:-5e-5}. GT NLL check (40 large-half captions + 60 held-out GT builds): if pooled
#   NLL/brick rises > 2% vs SFT, retrain at lr 2e-5 (the first run is kept as train/<arm>_lr<lr>); TRAINED is written
#   after it. The DPO kinds keep the final local_m5 hyperparameters and get the same GT NLL check (reported, not gating).
# v3 (2026-11-30 review thread): adds kind gtsft = plain GT SFT (NLL, no replay mix; the mix IS GT builds) on top of
#   an existing merged model A_REF (e.g. runs/guard_harvest/models/prefix_ep4); lr ${SFT_LR:-2e-5}, 1 epoch, eff. batch 16.
#   usage: A_REF=runs/guard_harvest/models/<dpo arm> K=3 bash sft_support/arm_v3.sh <arm> gtsft runs/guard_harvest/mix_gt_sft
# v5 (2026-11-30 planner thread): kind gtsft takes --epochs ${SFT_EP:-1} (default unchanged). RFT control = chosen-only NLL
#   on the 284 prefix pairs from SFT:  A_REF=AvaLovelace/BrickGPT SFT_LR=5e-5 SFT_EP=2 K=3 \
#   bash sft_support/arm_v5.sh rft_prefix_ep2 gtsft runs/guard_harvest/mix_prefix_only
# v5b (2026-11-30 cloud Controller): fix case order; "*)" sat before "gtsft)", so every gtsft arm FAILED "unknown kind gtsft".
# v2 (23:3x UTC, interim-readout brief): RESUMABLE and SUBSET-AWARE.
#   - A step is skipped when its output exists: training (arm_<arm>_TRAINED + adapter), Δlogp (pair_logp.json), GT NLL
#     (gt_nll.json), merge (models/<arm>/model.safetensors). Re-running the same command resumes the arm.
#   - EVAL_N (default 131): eval only the first EVAL_N prompts of the fixed eval order (run_baseline --limit; shards are
#     round-robin, so the subset is the first EVAL_N/K prompts of every shard). EVAL_N < 131 -> interim.py readout
#     (subset classify + paired comparison on the same prompts), marker arm_<arm>_INTERIM<N>, no DONE. A later run with
#     EVAL_N=131 continues the same eval dir (finished prompts are skipped) and does the full classification.
#   - The DPO kinds rpo / sft_then_dpo use TRL precompute_ref_log_probs once runs/guard_harvest/PRECOMPUTE_REF_OK exists
#     (written after the 16-pair check of precomputed vs on-the-fly reference log-probs).
#   usage: K=3 [EVAL_N=42] bash runs/guard_harvest/scripts/arm.sh <arm name> <kind: sft|dpo|rpo|sft_then_dpo> <mix dir>
# v5c (2026-12-01 bon thread): SPLIT_S3=s3://.../bon/split/<arm> uploads the merged model for a peer box (eval_peer.sh) and
#   pulls its generations; SH0/NS pick this box's shards; EVAL_GATE=<file> delays eval until it exists.
# Markers: runs/guard_harvest/arm_<arm>_{TRAINED,EVAL_DONE,INTERIM<N>,DONE,FAILED}; notes in runs/guard_harvest/status.txt.
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1
cd ~/brickgpt-project || exit 1
arm=$1; kind=$2; MIX=$3
G=runs/guard_harvest; L=$G/logs; S=$G/scripts; M=AvaLovelace/BrickGPT; K=${K:-3}; EVAL_N=${EVAL_N:-131}
TR=$G/train/$arm; MD=$G/models/$arm; R=$G/eval/$arm; mkdir -p $L $G/train $G/models $G/eval
note() { echo "$(date -u +%FT%TZ) [arm $arm] $*" >> $G/status.txt; }
fail() { note "FAILED: $*"; date -u +%FT%TZ > $G/arm_${arm}_FAILED; exit 1; }
run() { uv run --no-sync python "$@"; }
[ -f $MIX/train_mix.jsonl ] || fail "no $MIX/train_mix.jsonl"
RP=$G/replay/replay_pool.jsonl; HG=$G/replay/heldout_gt.json
[ -f $RP ] && [ -f $HG ] || fail "replay files missing ($G/replay)"
gtnll() { run $S/gt_nll.py --models sft "$@" --n 40 --extra_gt $HG --out $GTOUT >> $L/gtnll_$arm.log 2>&1; }
flagged() { python3 -c "import json,sys; r=json.load(open('$1'))['results']; sys.exit(0 if r[list(r)[-1]]['flag_forgetting'] else 1)"; }
relchg() { python3 -c "import json; r=json.load(open('$1'))['results']; print({k: r[k]['rel_change']['all'] for k in list(r)[1:]})"; }
train_sft() { run $S/train_sft_repair.py --pairs $MIX/train_mix.jsonl --replay $RP --replay_token_frac 0.5 --out $TR \
  --lr $1 --epochs 1 --bs 1 --grad_accum 16 > $L/train_$arm.log 2>&1; }   # effective batch 16 as bs 4 x ga 4; bs 1 caps
# the full-vocab logits of one micro-batch (a replay GT build is up to ~4.1k tokens; 4 of them padded = ~8 GB fp32 logits)
EV=""; [ -f $MIX/heldout_guard.jsonl ] && EV="--eval_pairs $MIX/heldout_guard.jsonl"
REF=$M; [ $kind = sft_then_dpo ] && REF=${A_REF:-$G/models/sft_support}
[ $kind = gtsft ] && { [ -n "$A_REF" ] || fail "gtsft needs A_REF"; REF=$A_REF; }
[ -d $REF ] || [ $REF = $M ] || fail "reference $REF missing"
D="--lr ${DPO_LR:-2e-4} --epochs ${DPO_EP:-2} --bs 4 --grad_accum 4 --beta 0.1 --max_length 6144 --no_merge"     # = final local_m5
PRE=""; case $kind in rpo|sft_then_dpo) [ -f $G/PRECOMPUTE_REF_OK ] && PRE="--precompute_ref_log_probs" ;; esac
GTOUT=$TR/gt_nll.json
if [ -f $G/arm_${arm}_TRAINED ] && [ -f $TR/adapter_model.safetensors ]; then
  note "resume: training already done ($(cat $G/arm_${arm}_TRAINED))"
else
  note "train start ($kind, ref $REF, K=$K${PRE:+, precomputed ref log-probs})"
  if [ $kind = sft ]; then
    LR1=${SFT_LR:-5e-5}
    train_sft $LR1 || fail "train (see $L/train_$arm.log)"
    rm -rf $TR/checkpoint-*
    gtnll $TR || fail "gt_nll (see $L/gtnll_$arm.log)"
    note "trained lr $LR1, 1 epoch, replay $(python3 -c "import json; r=json.load(open('$TR/wrap_summary.json'))['replay']; print(r['n_replay'], 'builds,', r['replay_target_tokens'], 'of', r['replay_target_tokens'] + r['repair_target_tokens'], 'target tokens')"); GT NLL rel change $(relchg $GTOUT)"
    if flagged $GTOUT && [ "$LR1" != 2e-5 ]; then
      note "forgetting flag (> 2%) at lr $LR1 -> retrain at lr 2e-5 (first run kept in ${TR}_lr$LR1)"
      rm -rf ${TR}_lr$LR1; mv $TR ${TR}_lr$LR1; mv $L/train_$arm.log $L/train_${arm}_lr$LR1.log
      train_sft 2e-5 || fail "train 2e-5 (see $L/train_$arm.log)"
      rm -rf $TR/checkpoint-*
      gtnll $TR || fail "gt_nll (see $L/gtnll_$arm.log)"
      note "trained lr 2e-5: GT NLL rel change $(relchg $GTOUT)"
    fi
    flagged $GTOUT && note "FLAG: GT NLL > 2% worse than SFT (continuing to eval; to report)"
  else
    case $kind in
      dpo)          run runs/gates_pilot/scripts/train_wrap.py --model $M --pairs $MIX/train_mix.jsonl $EV --out $TR $D ;;
      rpo)          run runs/gates_pilot/scripts/train_wrap.py --model $M --pairs $MIX/train_mix.jsonl $EV --out $TR $D --rpo_alpha 1.0 $PRE ;;
      sft_then_dpo) run runs/gates_pilot/scripts/train_wrap.py --model $REF --pairs $MIX/train_mix.jsonl $EV --out $TR $D $PRE ;;
      gtsft)        run $S/train_sft_repair.py --model $REF --pairs $MIX/train_mix.jsonl --out $TR --lr ${SFT_LR:-2e-5} \
                      --epochs ${SFT_EP:-1} --bs 1 --grad_accum 16 ;;
      *) fail "unknown kind $kind" ;;
    esac > $L/train_$arm.log 2>&1 || fail "train (see $L/train_$arm.log)"
    rm -rf $TR/checkpoint-*
  fi
  date -u +%FT%TZ > $G/arm_${arm}_TRAINED
  note "trained"
fi
if [ ! -f $TR/pair_logp.json ]; then
  P="$MIX/train_mix.jsonl"; [ -f $MIX/heldout_guard.jsonl ] && P="$P $MIX/heldout_guard.jsonl"
  run $S/pair_logp_by_variant.py --model $REF --adapter $TR --pairs $P --per_variant 300 --out $TR/pair_logp.json \
    > $L/pairlogp_$arm.log 2>&1
  rc=$?
  if [ $rc -eq 2 ] && [ $kind != sft ] && [ $kind != gtsft ]; then fail "R2 flag: chosen logp/brick < -0.5 (see $TR/pair_logp.json)"; fi
  [ $rc -ne 0 ] && [ $rc -ne 2 ] && fail "pair_logp crashed (see $L/pairlogp_$arm.log)"
  note "Δlogp by variant written ($TR/pair_logp.json), rc=$rc"
fi
if [ $kind != sft ] && [ ! -f $GTOUT ]; then
  if [ $kind = sft_then_dpo ] || [ $kind = gtsft ]; then gtnll $REF $REF:$TR; else gtnll $TR; fi && \
    note "GT NLL rel change vs SFT $(relchg $GTOUT)$(flagged $GTOUT && echo ' FLAG > 2%')" || note "gt_nll failed (non-fatal)"
fi
if [ ! -f $MD/model.safetensors ]; then
  run runs/gates34/scripts/merge_lora.py --model $REF --adapter $TR --out $MD > $L/merge_$arm.log 2>&1 || fail "merge"
fi
note "merged -> $MD; eval start (first $EVAL_N prompts, K=$K, shards ${SH0:-0}.. of ${NS:-$K})"
if [ -n "$SPLIT_S3" ]; then   # v5c: share the merged model with the peer box (split eval)
  aws s3 ls $SPLIT_S3/model/READY >/dev/null 2>&1 || { aws s3 cp $MD $SPLIT_S3/model/ --recursive --only-show-errors && \
    date -u +%FT%TZ > /tmp/ready_$arm && aws s3 cp /tmp/ready_$arm $SPLIT_S3/model/READY --only-show-errors && note "model uploaded for split eval"; }
fi
if [ -n "$EVAL_GATE" ]; then note "eval gate: waiting for $EVAL_GATE"; while [ ! -f "$EVAL_GATE" ]; do sleep 30; done; fi
for f in $R/generations/*.json; do [ -f "$f" ] && ! python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$f" 2>/dev/null \
  && { note "removing unreadable partial generation $f"; rm -f "$f"; }; done
for attempt in 1 2 3; do
  pids=()
  for i in $(seq ${SH0:-0} $((${SH0:-0} + K - 1))); do
    run -m brickrl.run_baseline --setting rs --eval runs/final/data/eval_tablechair.json --limit $EVAL_N --out $R \
      --model $MD --seed 42 --shard $i --num_shards ${NS:-$K} >> $L/eval_${arm}_s$i.log 2>&1 &
    pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
  if [ -n "$SPLIT_S3" ]; then   # v5c: pull the peer's generations until complete (max 90 min)
    for t in $(seq 1 180); do
      aws s3 sync $SPLIT_S3/gens/ $R/generations/ --only-show-errors
      m=$(python3 -c "import json,os; e=json.load(open('runs/final/data/eval_tablechair.json'))[:$EVAL_N]; print(sum(os.path.exists('$R/generations/%s.json' % x['object_id']) for x in e))")
      [ "$m" -ge $EVAL_N ] && break; sleep 30
    done
  fi
  n=$(python3 -c "import json,os; e=json.load(open('runs/final/data/eval_tablechair.json'))[:$EVAL_N]; print(sum(os.path.exists('$R/generations/%s.json' % x['object_id']) for x in e))")
  note "eval attempt $attempt: rc=$rc, $n/$EVAL_N"
  [ "$n" -ge $EVAL_N ] && break
  sleep 30
done
[ "$n" -ge $EVAL_N ] || fail "eval incomplete ($n/$EVAL_N)"
if [ $EVAL_N -lt 131 ]; then
  run $S/interim.py --run $R --name $arm --n $EVAL_N > $L/interim_${arm}_$EVAL_N.log 2>&1 || fail "interim readout"
  date -u +%FT%TZ > $G/arm_${arm}_INTERIM$EVAL_N
  note "INTERIM$EVAL_N DONE -> ${R}_interim$EVAL_N/interim.md (eval paused at $EVAL_N/131; rerun with EVAL_N=131 to resume)"
  exit 0
fi
date -u +%FT%TZ > $G/arm_${arm}_EVAL_DONE
run runs/final/scripts/make_per_sample.py --run $R --eval runs/final/data/eval_tablechair.json >> $L/per_sample.log 2>&1
GUR=""; [ -f ~/gurobi.lic ] && GUR="--gurobi"
run -m brickrl.classify_failures --run $R $GUR --tols 0 1e-6 --cutoff 119 --out $R/failures.json \
  --baseline runs/final/sft/failures.json > $L/classify_$arm.log 2>&1 || fail "classify"
run $S/gp_summary.py --new $R --name $arm --ref_root runs/final --out $R/gp_summary > $L/gp_summary_$arm.log 2>&1 || fail "summary"
note "DONE (gurobi: ${GUR:-no licence here}) -> $R/gp_summary.md"
date -u +%FT%TZ > $G/arm_${arm}_DONE
