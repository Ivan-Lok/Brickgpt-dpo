# Repair v2 spec (Ivan 2026-11-30 16:00 ET): 10 training cases, fast

Cases: 10 of the 284 rollback pairs (train_prefix.jsonl), random seed 0. Training captions ONLY (never the eval 131).
Input build = model prefix + its GG continuation (full rejected build).

## Step 1: judge (deepseek-flash, vision; confirm with one test call first)
User message: caption + 2 images of GT (2 angles) + 2 images of the model build (2 angles, floating parts red)
+ GT stats (bricks, height, bbox). Prompt: "GT may be imperfect; use it only for size and part layout, do not copy."
Ask: which layers are wrong and what they should become (plain text, <= 8 lines).
Render: matplotlib voxels, ~1 s per image, 2 workers.

## Step 2: plan (deepseek-v4-pro or deepseek-flash, text)
Input: caption, GT stats, model build as per-layer bbox + brick list, judge text.
Output JSON: {"why": "...", "layers": [{"z": k, "keep": true} | {"z": k, "rects": [[x0,x1,y0,y1],...]}, ...]} for every
layer 0..top (free choice per layer; no A/B/C split). Minimal rules: connect to ground; height <= GT height + 2.
Code: keep layers -> original bricks; rect layers -> tile_layer (pipeline.py), then holefill. Pick the BEST attempt
(fewest floating), not the last.

## Objective (tell the LLM in the prompt; compute in code)
Hard: connected, Gurobi stable tol 0, no collision, in bounds, 14 brick types.
Score (each normalised 0-1, equal weights for now):
+ flatness: 1 - top/seat hole fraction; + backrest layer consistency (chairs)
- small-brick share
- size deviation: |height - GT height| / GT height, and |n_bricks/GT n - 1|
- edit size: changed cells / union with the model build (smaller = more on-policy)
(+ CLIP later on the box GPU; skip for this 10-case pilot.)

## Speed (target ~5 min total)
- Run all 10 cases in parallel (ThreadPool 10) for both API steps; 1 attempt + at most 1 retry.
- tile_layer: cut random tries from 60 to 15.
- Gurobi: one batched SSM call for all 10 (run_gurobi.sh).
- Output: diag_1130/S_v2_compare.png (caption | GT | model build | repair, with score + Gurobi), JSON in diag_1130/repair_v2/.
