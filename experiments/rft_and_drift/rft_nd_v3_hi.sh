#!/bin/bash
# rft_nd_v3_hi (Fable 2 21:16Z on Ivan's word; red-team condition: deduped train file rft_nd_v3d_train.json). AI-generated (Claude Controller) 2026-12-01.
# = rft_nd_v3 recipe but 6 epochs (lr 2e-4 linear decay over 6 ep), checkpoint per epoch (train_sft_repair_ckpt.py = copy, save_strategy epoch),
# per-epoch held-out + train logp vs ep2, dev131 + densguard on epoch 6, opening/duplicate stats for ep2 / v3 / v3_hi.
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache GRB_LICENSE_FILE=$HOME/gurobi.lic PYTHONUNBUFFERED=1 PYTHONPATH=src
cd ~/brickgpt-project; I=runs/rft_nd_v3_inputs; R=runs/rft_train/rft_nd_v3_hi; mkdir -p $R; S3=s3://brickgpt-results-collector/west/fs/home/ubuntu/brickgpt-project
st(){ echo "$(date -u +%FT%TZ) $*" | tee -a $R/status.txt; }
[ -f $R/CANCEL ] && { st "cancelled"; exit 0; }
st "waiting for $I/rft_nd_v3d_train.json + .sha (red team)"
until [ -f $I/rft_nd_v3d_train.json ] && [ -f $I/rft_nd_v3d_train.sha ]; do [ -f $R/CANCEL ] && { st "cancelled"; exit 0; }; sleep 30; done
[ "$(sha256sum $I/rft_nd_v3d_train.json | cut -c1-16)" = "$(cut -c1-16 $I/rft_nd_v3d_train.sha)" ] || { st "v3d sha mismatch"; exit 2; }
python3 - <<'P'
import json
d = json.load(open("runs/rft_nd_v3_inputs/rft_nd_v3d_train.json"))
with open("runs/rft_nd_v3_inputs/rft_nd_v3d_train_pairs.jsonl", "w") as f:
    for r in d:
        f.write(json.dumps(dict(pair_id=r["sample_id"], uid=r["uid"], caption=r["caption"], prefix_txt="", chosen_txt=r["bricks_txt"], chosen_eos=True,
                                rejected_txt="", rejected_eos=False)) + "\n")
print(len(d))
P
sha256sum $I/rft_nd_v3d_train.json $I/rft_nd_v3_heldout20.json harvest2/train_sft_repair_ckpt.py src/brickrl/train_dpo.py harvest2/rft_nd_v3_hi.sh harvest2/rft_logp_multi.py runs/final/models/prefix/model.safetensors > $R/inputs.sha256
t0=$(date +%s); st "train start (6 ep)"
uv run --no-sync python harvest2/train_sft_repair_ckpt.py --model runs/final/models/prefix --pairs $I/rft_nd_v3d_train_pairs.jsonl \
  --out $R/adapter --lr 2e-4 --epochs 6 --bs 1 --grad_accum 16 --seed 0 > $R/train.log 2>&1; rc=$?; st "trained rc=$rc wall_s=$(( $(date +%s) - t0 ))"; [ $rc -eq 0 ] || exit 3
CK=$(ls -d $R/adapter/checkpoint-* | sort -t- -k2 -n); st "ckpts: $(echo $CK | tr '\n' ' ')"
aws s3 sync $R $S3/$R --only-show-errors
uv run --no-sync python harvest2/rft_logp_multi.py runs/final/models/prefix $I/rft_nd_v3_heldout20.json $I/rft_nd_v3d_train.json $R/logp_epochs.json $CK > $R/logp.log 2>&1
st "logp rc=$?"; aws s3 sync $R $S3/$R --only-show-errors; touch $R/LOGP_DONE
LAST=$(echo "$CK" | tail -1)
uv run --no-sync python harvest2/merge_one.py runs/final/models/prefix $LAST runs/fvb_eval_models/rft_nd_v3_hi rft_nd_v3_hi "RFT-nd v3_hi (6 ep, deduped v3d), epoch-6 ckpt" > $R/merge.log 2>&1; st "merge rc=$?"
bash harvest2/dev131_eval.sh rft_nd_v3_hi runs/fvb_eval_models/rft_nd_v3_hi all
uv run --no-sync python harvest2/rftnd_densguard.py runs/fvb_eval/rft_nd_v3_hi > $R/densguard.log 2>&1; st "densguard rc=$?"
V3=runs/fvb_eval/rft_nd_v3; [ -d $V3 ] || V3=runs/fvb_eval/rft_nd_v3_underdosed
python3 harvest2/open_dup.py $R/open_dup.json runs/final/prefix $V3 runs/fvb_eval/rft_nd_v3_hi > $R/open_dup.log 2>&1; st "open_dup rc=$?"
aws s3 sync runs/fvb_eval/rft_nd_v3_hi $S3/runs/fvb_eval/rft_nd_v3_hi --only-show-errors
aws s3 sync runs/fvb_eval_models/rft_nd_v3_hi $S3/runs/fvb_eval_models/rft_nd_v3_hi --only-show-errors
aws s3 sync $R $S3/$R --only-show-errors; touch $R/HI_DONE; st "HI_DONE total_wall_s=$(( $(date +%s) - t0 ))"
