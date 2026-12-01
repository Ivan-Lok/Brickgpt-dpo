# Repair v4 — explicit prompt (Ivan 2026-11-30 17:53 ET). Implement as written; do not redesign.
Files: prompt_v4.py (SYSTEM text, few-shot builder, feedback texts), PROMPT_v4_full_example.md (full rendered messages for one real case, ~12k tokens).
Changes vs v3 (root causes in ../../diag_1130/repair_v3/transcripts/):
1. Prefix LOCKED IN CODE: prefix bricks always copied; plan covers only z >= z_start (top layer of prefix: add-only).
   v3 bug: cases_unpaired125.json had prefix_len=None for all 125 → nothing locked. Take prefix_len from the harvest_tc
   rollback log (attempt record); else prompt_v4.find_prefix_len (cut before first ungrounded brick).
2. GT = truth: full per-layer GT grid side by side with the model build (not stats only).
3. 3 few-shot examples = Claude pilot repairs (train_prefix idx 129,144,166; Gurobi-stable), as user/assistant turns.
4. No part-list step (its "seat 12x12" example caused the same chair template).
Loop: planner deepseek-chat (json_object, temp 0.3/0.5/0.7/0.9 for 4 plans) → realize (prefix + tile rects + holefill + drop ungrounded)
→ if floating: FB_FLOAT → vision blind + check (deepseek-flash, unchanged from v3; LOG reasoning_content) → FB_VISION → Gurobi → FB_UNSTABLE. Max 3 rounds.
Keep v3 filters except small-share ±10pp (report it, do not filter). Add: GT cell-IoU after aligning bbox (report), pairwise Jaccard dedupe.
LOG EVERYTHING: full messages sent, raw responses incl. reasoning_content, per-round realize stats, Gurobi. Same 10 cases as v3 west_run1 (seed 0) for comparison.
