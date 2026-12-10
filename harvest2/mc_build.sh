cd /home/ubuntu/brickgpt-project; export PATH=$HOME/.local/bin:$PATH PYTHONPATH=src HF_HOME=$HOME/hf_cache
W=s3://brickgpt-results-collector/west/fs/home/ubuntu/brickgpt-project
until aws s3 ls $W/runs/harvest_cat/HARVEST_DONE_west > /dev/null 2>&1; do sleep 15; done
mkdir -p runs/harvest_cat/west_copy runs/harvest_sft2/west_copy
aws s3 sync --quiet $W/runs/harvest_cat runs/harvest_cat/west_copy --exclude "*" --include "rollbacks_west_w*.jsonl"
aws s3 sync --quiet $W/runs/harvest_sft2 runs/harvest_sft2/west_copy --exclude "*" --include "rollbacks_west_w*.jsonl"
aws s3 sync --quiet $W/data data --exclude "*" --include "pool_cat_west.jsonl.unfiltered"
echo "rows east $(cat runs/harvest_cat/rollbacks_east_w*.jsonl | wc -l) west $(cat runs/harvest_cat/west_copy/rollbacks_west_w*.jsonl | wc -l)"
uv run --no-sync python -m brickrl.build_pairs --rollbacks runs/harvest_cat/rollbacks_east_w*.jsonl runs/harvest_cat/west_copy/rollbacks_west_w*.jsonl --out_dir runs/harvest_cat/pairs_all --m 5 --max_pairs_per_caption 3 > runs/harvest_cat/bp_all.log 2>&1; echo "bp mc rc=$?"
uv run --no-sync python -m brickrl.build_pairs --rollbacks runs/harvest_sft2/rollbacks_east_w*.jsonl runs/harvest_sft2/west_copy/rollbacks_west_w*.jsonl --out_dir runs/harvest_sft2/pairs_ct_new --m 5 --max_pairs_per_caption 3 > runs/harvest_sft2/bp_ct.log 2>&1; echo "bp ct rc=$?"
uv run --no-sync python harvest2/mc_build.py 2> runs/prefix_big/mc_build.err | tail -1
aws s3 sync --quiet runs/prefix_big s3://brickgpt-results-collector/xfer/prefix_big
