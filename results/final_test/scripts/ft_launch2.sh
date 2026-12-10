#!/bin/bash
# Fresh test launcher v2 (2026-12-10, Ivan go 01:56Z). Same as ft_launch.sh but: fresh_test_200 only; East ld72+ep4, West sft+ep2;
# SFT re-merged on root disk (nvme instance store wiped on stop). AI-generated (Claude).
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1 PYTHONPATH=src
cd ~/brickgpt-project; B=$1; X=s3://brickgpt-results-collector/xfer/fresh3; mkdir -p runs/fresh; Q=runs/fresh/status_$B.txt
st(){ echo "$(date -u +%FT%TZ) [fresh $B] $*" | tee -a $Q; }
if [ $B = east ]; then VN=ld72; VM=runs/fvb_eval_models/ld72_merged; OTHER=west; RUN="ld72=runs/fvb_eval_models/ld72_merged ep4=runs/fvb_eval_models/prefix_ep4"
  if [ ! -f $VM/model.safetensors ]; then st "re-merging LD-72 (merge_lora, nvme wiped)"; uv run --no-sync python runs/gates34/scripts/merge_lora.py --adapter runs/ld_train/ld_prefix_72 --out $VM > runs/fresh/merge_ld72.log 2>&1; st "ld72 merge rc=$? sha16 $(sha256sum $VM/model.safetensors | cut -c1-16)"; fi
else VN=sft; VM=runs/fvb_eval_models/sft_merged; OTHER=east; RUN="sft=runs/fvb_eval_models/sft_merged ep2=runs/final/models/prefix"
  if [ ! -f $VM/model.safetensors ]; then st "re-merging SFT (scale 0)"; uv run --no-sync python harvest2/scale_merge.py runs/ld_train/ld_prefix_72_from_east 0 $VM > runs/fresh/merge_sft.log 2>&1; st "sft merge rc=$? $(grep SCALE_MERGE runs/fresh/merge_sft.log)"; fi
fi
st "verify $VN start"
bash harvest2/ft_verify.sh $VN $VM > /dev/null 2>&1; V=$(tail -1 runs/fresh/verify/$VN/VERDICT.txt); st "verify $VN: $(head -1 runs/fresh/verify/$VN/VERDICT.txt) -> $V"
aws s3 cp --quiet runs/fresh/verify/$VN/VERDICT.txt $X/VERDICT_$B.txt
until aws s3 cp --quiet $X/VERDICT_$OTHER.txt runs/fresh/VERDICT_$OTHER.txt 2>/dev/null; do sleep 30; done
VO=$(tail -1 runs/fresh/VERDICT_$OTHER.txt); SMP=up; [ "$V" = PASS ] && [ "$VO" = PASS ] && SMP=fast; st "verdicts $B=$V $OTHER=$VO -> sampler $SMP"
SETS=fresh_test_200 exec bash harvest2/ft_run2.sh $B $SMP $RUN
