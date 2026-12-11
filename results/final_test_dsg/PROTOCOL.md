# Final test DSG protocol (fixed 2026-12-10 ~23:00Z, BEFORE any final-test DSG answer was seen)
AI-generated (Claude), see AI_USE_LOG. Same pipeline as dev131 Table 1 (dsg/ folder), no metric changes.

- Set: fresh_test_200 (200 prompts). Generations: S3 {east,west}/.../runs/fresh/fresh_test_200/<arm>/generated_dataset.json
  (same files as Brickgpt-dpo results/final_test/, commit 10f8817). Stability labels: same run's failures.json (Gurobi, tol 0 and 1e-6).
- Arms: sft (BrickGPT SFT baseline), ep4 (DPO-72 / prefix ep4), ld72 (LD-DPO-72); extra: ep2, gt (ground-truth bricks, ceiling reference).
- Questions: fresh_test/dsg_questions_fresh200.json, pre-generated 2026-12-01 06:19Z (deepseek-chat), unchanged.
- Views: dsg/views_txt.py from `output` brick text (gt: `gt_bricks`) -> 2x2 voxel grid ("grid" variant, same as dev131 Table 1).
- Judges: answer.py deepseek-flash (thinking off, temp 0, seed 0); gemini.py gemini-3.1-flash-lite, GEMINI_MEDIA_RES=medium, seed 0.
- Score per build = answer.py score(): fraction of questions passed after dependency rule (child fails if parent fails). Missing answer = no.
- Parse failures: re-run once (scripts' resume skips parse_ok rows); any remaining failure is kept as scored (all no) and counted in report.
- Stats (stats.py): mean over 200 prompts, 95% percentile bootstrap CI (10k, rng 0); paired diff vs SFT with two-sided sign-flip
  permutation test (100k, rng 0); LD-72-stable subset (ld72 stable@0) DSG ld72 vs sft on the same prompts;
  stable&faithful = stable@0 AND DSG >= 0.8 (per judge), rate + bootstrap CI, exact McNemar vs SFT (and ld72 vs ep4).
- Report whatever comes out. No re-scoring, no threshold or question changes after seeing results.
