# LLM repair pipeline (DeepSeek) — AI-generated 2026-11-30, declare in AI_USE_LOG.md

Goal: for each of the 284 rollback pairs (train_prefix.jsonl), ask an LLM to plan a repaired continuation from the model's
stable prefix, looking at caption + GT (loose reference) + the model's GG'd continuation. Code turns the plan into bricks.

Steps (from a cloud thread that has DEEPSEEK_API_KEY + AWS env vars; api.deepseek.com is allowed in the environment):
1. `python3 pipeline.py --ids 45 129 144 166 244 --out runs/pilot1` (or `--n 10 --seed 0`). `--dry` prints the prompt.
   - LLM returns JSON: per-layer rectangles. Code tiles them with large staggered bricks (search avoids floating parts),
     then fills small enclosed holes in the top/seat layer and backrest (skipped if caption says slatted/open/...).
   - Retries up to 2x with feedback if floating > 0 or too tall.
2. `bash run_gurobi.sh runs/pilot1` — Gurobi stability (tol 0) of rejected / chosen / repair on the East box
   (needs tools/boxctl.sh from Ivan-Lok/brickgpt-nightwatch PR #1 at /tmp/nw/tools/boxctl.sh, or set BOXCTL=).
3. `python3 render.py runs/pilot1` -> runs/pilot1/compare.png (rejected | chosen | LLM repair | GT).

Files: gt_by_uid.json = GT builds for the 150 uids (from the box HF cache). brickrl/ = connectivity check (copy).
runs/_selftest_not_llm/ = a pipeline self-test with a HAND-WRITTEN plan (not an LLM output); Gurobi stable.
Open questions for Ivan: which cases to repair vs redo (see thread), DPO vs SFT use, base-model logp filter (needs GPU).
