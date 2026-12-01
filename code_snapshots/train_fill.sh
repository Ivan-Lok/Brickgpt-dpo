#!/bin/bash
# fvb_fill single-arm DPO on West (AI-generated, Claude cloud Controller, 2026-12-01; Fable 2 spec 18:16Z). STAGED: run only on Fable 2 go.
# it1 recipe except --epochs 9 (8 steps/epoch = 72 steps). Then merge ckpt-24 (epoch 3, fixed in advance) -> fvb_fill_s24, S3; then Δlogp passes (report-only).
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1 PYTHONPATH=src
cd ~/brickgpt-project; I=runs/fvb_train_inputs/fill_20261201T1815Z; TAG=fill_20261201T1815Z; R=runs/fvb_train/$TAG; out=$R/fvb_fill
M=runs/final/models/prefix; mkdir -p $R; S3=s3://brickgpt-results-collector/west/fs/home/ubuntu/brickgpt-project
st(){ echo "$(date -u +%FT%TZ) $*" | tee -a $R/status.txt; }
P=$I/fill_train.jsonl; H=$I/fill_heldout.jsonl
[ "$(sha256sum $P | cut -c1-16)" = cef83e889fcbc3d7 ] && [ "$(sha256sum $H | cut -c1-16)" = 88e01b352c4fb56f ] || { st "pair sha mismatch"; exit 2; }
n=$(wc -l < $P); spe=$(( ( (n + 3) / 4 + 3 ) / 4 )); [ $spe -eq 8 ] || { st "steps/epoch $spe != 8"; exit 5; }
SHA=$(sha256sum src/brickrl/train_dpo.py | cut -d' ' -f1)
[ "$SHA" = d67763653350fef0438b00b94322ca16d3d608c7c48306600244aba08c58c755 ] || { st "train_dpo.py sha mismatch $SHA"; exit 4; }
st "pair sha OK, n=$n, steps/epoch=$spe; waiting for idle GPU"
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 20; done
ARGS="--lr 2e-4 --epochs 9 --bs 4 --grad_accum 4 --beta 0.1 --max_length 6144 --rpo_alpha 1.0 --precompute_ref_log_probs --no_merge --seed 0"
python3 - "$out" "$P" "$H" "$SHA" "$M" "$ARGS" <<'PY'
import json, sys, hashlib, socket, os, datetime
out, p, h, sha, m, args = sys.argv[1:]; os.makedirs(out, exist_ok=True)
Hs = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
json.dump(dict(arm="fvb_fill", train_dpo_sha256=sha, pairs=p, pairs_sha256=Hs(p), n_pairs=sum(1 for _ in open(p)), heldout=h, heldout_sha256=Hs(h),
               n_heldout=sum(1 for _ in open(h)), init_and_ref=m, seed=0, host=socket.gethostname(), args=args, eval_ckpt="checkpoint-24 (epoch 3, fixed in advance)",
               start=datetime.datetime.now(datetime.timezone.utc).isoformat()), open(f"{out}/meta.json", "w"), indent=1)
PY
st "start training"; t0=$(date +%s)
uv run --no-sync python -m brickrl.train_dpo --model $M --pairs $P --eval_pairs $H --out $out $ARGS > $R/train_fvb_fill.log 2>&1
rc=$?; st "trained rc=$rc wall_s=$(( $(date +%s) - t0 ))"; [ $rc -eq 0 ] || exit 6
[ -d $out/checkpoint-24 ] || { st "checkpoint-24 missing"; exit 7; }
uv run --no-sync python harvest2/merge_one.py $M $out/checkpoint-24 runs/fvb_eval_models/fvb_fill_s24 fvb_fill_s24 "post-hoc fill-balanced arm (fvb_fill epoch3 ckpt-24)" > $R/merge.log 2>&1
st "merge rc=$?"; aws s3 sync runs/fvb_eval_models/fvb_fill_s24 $S3/runs/fvb_eval_models/fvb_fill_s24 --only-show-errors; st "merged model on S3"; touch $R/MERGED
CK=$(ls -d $out/checkpoint-* | sort -t- -k2 -n)
uv run --no-sync python harvest2/fvb_dlogp_epochs.py $M $H $out/dlogp_epochs.json $CK > $R/dlogp_heldout.log 2>&1; st "dlogp heldout rc=$?"
uv run --no-sync python harvest2/fvb_dlogp_epochs.py $M $P $out/dlogp_epochs_on_own_train.json $CK > $R/dlogp_train.log 2>&1; st "dlogp train rc=$?"
aws s3 sync $R $S3/$R --only-show-errors --exclude "*/checkpoint-*/optimizer.pt"; touch $R/FILL_DONE; st "FILL_DONE total_wall_s=$(( $(date +%s) - t0 ))"
