#!/bin/bash
# sft_feedback2 arm = v2 feedback format (src_fb2, fb2_mix.jsonl); copy of arm_fb.sh (AI-generated, 2026-11-30). Steps:
#   train (train_sft_repair.py on <mix>/fb_mix.jsonl = the plain sft_repair mix + fb_brick + fb_eos examples, with the
#   same replay (50% of target tokens) / 1 epoch / GT NLL 2% check as sft_repair; lr ${FB_LR:-2e-5} = the lr of the final
#   sft_repair, per the coordinator's 23:17 brief; a > 2% rise is flagged, not retrained) -> fp32 merge ->
#   eval WITH guard mode "feedback" via geval.sh (RS on / RB off, seed 42, cap 20, event log on; EVAL_N < 131 = interim
#   readout on the first EVAL_N prompts of the fixed eval order, resumable to 131).
#   The feedback-mode guard is the new connectivity_guard.py, run from src_fb/ (PYTHONPATH) so that src/ stays the
#   frozen harvest code. Resumable: training / merge are skipped when their outputs exist.
#   usage: K=3 [EVAL_N=42] bash runs/guard_harvest/scripts/arm_fb.sh <mix dir>
# Markers: runs/guard_harvest/arm_sft_feedback_{TRAINED,FAILED}, arm_sft_feedback_fbguard_{INTERIM<N>,DONE,FAILED}.
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1
cd ~/brickgpt-project || exit 1
MIX=$1; arm=sft_feedback2
G=runs/guard_harvest; L=$G/logs; S=$G/scripts; M=AvaLovelace/BrickGPT; K=${K:-3}; FB=$HOME/brickgpt-project/src_fb2
TR=$G/train/$arm; MD=$G/models/$arm; mkdir -p $L $G/train $G/models $G/eval
note() { echo "$(date -u +%FT%TZ) [arm $arm] $*" >> $G/status.txt; }
fail() { note "FAILED: $*"; date -u +%FT%TZ > $G/arm_${arm}_FAILED; exit 1; }
run() { uv run --no-sync python "$@"; }
RP=$G/replay/replay_pool.jsonl; HG=$G/replay/heldout_gt.json
[ -f $MIX/fb2_mix.jsonl ] || fail "no $MIX/fb2_mix.jsonl"
[ -f $RP ] && [ -f $HG ] || fail "replay files missing ($G/replay)"
grep -q '"feedback"' $FB/brickrl/connectivity_guard.py 2>/dev/null || fail "src_fb has no feedback-mode guard"
GTOUT=$TR/gt_nll.json
gtnll() { run $S/gt_nll.py --models sft "$@" --n 40 --extra_gt $HG --out $GTOUT >> $L/gtnll_$arm.log 2>&1; }
flagged() { python3 -c "import json,sys; r=json.load(open('$1'))['results']; sys.exit(0 if r[list(r)[-1]]['flag_forgetting'] else 1)"; }
relchg() { python3 -c "import json; r=json.load(open('$1'))['results']; print({k: r[k]['rel_change']['all'] for k in list(r)[1:]})"; }
train_fb() { run $S/train_sft_repair.py --pairs $MIX/fb2_mix.jsonl --replay $RP --replay_token_frac 0.5 --out $TR \
  --lr $1 --epochs 1 --bs 1 --grad_accum 16 > $L/train_$arm.log 2>&1; }   # effective batch 16 as bs 4 x ga 4; bs 1 caps
# the full-vocab logits of one micro-batch (a replay GT build is up to ~4.1k tokens; 4 of them padded = ~8 GB fp32 logits)
LR=${FB_LR:-2e-5}
if [ -f $G/arm_${arm}_TRAINED ] && [ -f $TR/adapter_model.safetensors ]; then
  note "resume: training already done ($(cat $G/arm_${arm}_TRAINED))"
else
  note "train start (fb_mix + replay, lr $LR, 1 epoch, K=$K)"
  train_fb $LR || fail "train (see $L/train_$arm.log)"
  rm -rf $TR/checkpoint-*
  gtnll $TR || fail "gt_nll (see $L/gtnll_$arm.log)"
  note "trained lr $LR, replay $(python3 -c "import json; r=json.load(open('$TR/wrap_summary.json'))['replay']; print(r['n_replay'], 'builds,', r['replay_target_tokens'], 'of', r['replay_target_tokens'] + r['repair_target_tokens'], 'target tokens')"); GT NLL rel change $(relchg $GTOUT)"
  flagged $GTOUT && note "FLAG: GT NLL > 2% worse than SFT at lr $LR (continuing to eval; to report)"
  date -u +%FT%TZ > $G/arm_${arm}_TRAINED
fi
if [ ! -f $MD/model.safetensors ]; then
  run runs/gates34/scripts/merge_lora.py --model $M --adapter $TR --out $MD > $L/merge_$arm.log 2>&1 || fail "merge"
  note "merged -> $MD"
fi
bash $S/geval.sh sft_feedback2_fbguard $MD feedback $FB || fail "feedback-guard eval (see status lines of sft_feedback_fbguard)"
