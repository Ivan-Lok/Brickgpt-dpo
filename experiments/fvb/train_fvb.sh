#!/bin/bash
# FVB DPO training, 2 arms (AI-generated, Claude cloud Controller, 2026-12-01; Fable 2 spec, modelled on edit_pairs/trainA.sh).
# STAGED ONLY: run needs Fable 2's go. Needs an idle GPU (pause harvest first). Arms run sequentially, same seed.
# usage: bash harvest2/train_fvb.sh <tag> <phys_pairs> <phys_heldout> <stab_pairs> <stab_heldout>
# out: runs/fvb_train/<tag>/{FVB_phys,stab_h2}/ (checkpoint + eval each epoch, meta.json, dlogp_epochs.json)
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1 PYTHONPATH=src
cd ~/brickgpt-project
TAG=$1; M=runs/final/models/prefix; R=runs/fvb_train/$TAG; mkdir -p $R
[ $# -eq 5 ] || { echo "usage: $0 <tag> <phys_pairs> <phys_heldout> <stab_pairs> <stab_heldout>"; exit 2; }
for f in $2 $3 $4 $5; do [ -s $f ] || { echo "missing $f"; exit 2; }; done
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy: pause harvest/sampling first"; exit 3; }
SHA=$(sha256sum src/brickrl/train_dpo.py | cut -d' ' -f1)
[ "$SHA" = d67763653350fef0438b00b94322ca16d3d608c7c48306600244aba08c58c755 ] || { echo "train_dpo.py sha mismatch: $SHA"; exit 4; }
st(){ echo "$(date -u +%FT%TZ) $*" | tee -a $R/status.txt; }
run_arm(){ name=$1; p=$2; h=$3; out=$R/$name
  [ -f $out/eval_metrics.json ] && { st "skip $name (done)"; return; }
  st "start $name"; t0=$(date +%s)
  python3 - "$out" "$p" "$h" "$SHA" "$M" <<'PY'
import json, sys, hashlib, socket, os, datetime
out, p, h, sha, m = sys.argv[1:]; os.makedirs(out, exist_ok=True)
H = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
json.dump(dict(train_dpo_sha256=sha, pairs=p, pairs_sha256=H(p), n_pairs=sum(1 for _ in open(p)), heldout=h, heldout_sha256=H(h),
               n_heldout=sum(1 for _ in open(h)), init_and_ref=m, seed=0, host=socket.gethostname(),
               start=datetime.datetime.utcnow().isoformat() + "Z",
               args="--lr 2e-4 --epochs 6 --bs 4 --grad_accum 4 --beta 0.1 --max_length 6144 --rpo_alpha 1.0 --precompute_ref_log_probs --no_merge --seed 0"),
          open(f"{out}/meta.json", "w"), indent=1)
PY
  uv run --no-sync python -m brickrl.train_dpo --model $M --pairs $p --eval_pairs $h --out $out --lr 2e-4 --epochs 6 --bs 4 \
    --grad_accum 4 --beta 0.1 --max_length 6144 --rpo_alpha 1.0 --precompute_ref_log_probs --no_merge --seed 0 > $R/train_$name.log 2>&1
  rc=$?; st "trained $name rc=$rc wall_s=$(( $(date +%s) - t0 ))"; [ $rc -eq 0 ] || return
  CK=$(ls -d $out/checkpoint-* | sort -t- -k2 -n)
  uv run --no-sync python harvest2/fvb_dlogp_epochs.py $M $h $out/dlogp_epochs.json $CK > $R/dlogp_$name.log 2>&1
  st "dlogp $name rc=$? total_wall_s=$(( $(date +%s) - t0 ))"; }
run_arm FVB_phys $2 $3
run_arm stab_h2 $4 $5
aws s3 sync $R s3://brickgpt-results-collector/$(hostname | grep -q 76-207 && echo east || echo west)/fs/home/ubuntu/brickgpt-project/$R --only-show-errors --exclude "*/checkpoint-*/optimizer.pt"
st "ALL_DONE"; touch $R/ALL_DONE
