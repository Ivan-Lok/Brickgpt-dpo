# fresh_cat DSG protocol (fixed 2026-12-11 ~01:40Z, BEFORE any fresh_cat DSG answer was seen)
AI-generated (Claude), see AI_USE_LOG. Identical to results/final_test_dsg/PROTOCOL.md except the set and the questions.
- Set: fresh_cat (127 prompts, 14 non-chair/table categories, sha ff7784be). Generations + Gurobi labels: results/fresh_cat/raw/{sft,ld72}/.
- Arms: fc_sft (SFT), fc_ld72 (LD-DPO-72), fc_gt (GT bricks, ceiling reference).
- Questions: NEW, dsg/gen_questions.py unchanged (deepseek-chat, temp 0), generated 2026-12-11 01:35Z -> dsg_questions_fresh_cat.json, 127/127 ok, unchanged after.
  Caveat: generator few-shot and answer prompt text say "furniture" (unchanged on purpose = same pipeline).
- Views: dsg/views_txt.py grid variant. Judges: answer.py deepseek-flash, gemini.py gemini-3.1-flash-lite medium, seed 0.
- Stats: final_test_dsg/stats.py logic (bootstrap 10k, sign-flip 100k, rng 0; LD-72-stable subset; stable&faithful = stable@0 & DSG>=0.8, exact McNemar).
- Report whatever comes out. No re-scoring, no threshold or question changes after seeing results.
