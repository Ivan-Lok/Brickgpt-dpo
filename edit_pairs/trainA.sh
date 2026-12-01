# A-pilot + A-ctrl (AI-generated, Claude, 2026-12-01; plan notes/layercut_infill_design.md §8). ep2 init/ref, rpo 1.0.
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
cd ~/brickgpt-project; mkdir -p edit_pairs/runs
M=runs/final/models/prefix
for arm in A:pilot_pairs A_ctrl:pilot_ctrl; do
  name=${arm%%:*}; p=${arm##*:}; out=edit_pairs/runs/$name
  [ -f $out/eval_metrics.json ] && continue
  echo "$(date -u +%FT%TZ) start $name" >> edit_pairs/runs/status.txt
  PYTHONPATH=src uv run --no-sync python -m brickrl.train_dpo --model $M --pairs edit_pairs/$p.jsonl \
    --eval_pairs edit_pairs/${p}_heldout.jsonl --out $out --lr 2e-4 --epochs 2 --bs 4 --grad_accum 4 --beta 0.1 \
    --max_length 6144 --rpo_alpha 1.0 --precompute_ref_log_probs > edit_pairs/runs/train_$name.log 2>&1
  echo "$(date -u +%FT%TZ) done $name rc=$?" >> edit_pairs/runs/status.txt
done
