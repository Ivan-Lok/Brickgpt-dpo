# Repair v3 spec (Ivan 2026-11-30 16:32 ET): closed loop render → check → fix. First run: 10 cases.

## Data
- Source: harvest_tc rollback logs (S3 mac/project/runs/harvest_tc/data/rollbacks_tc_w*.jsonl). Each attempt has
  attempt_txt (full build), prefix_len (stable cut), floating_idx, stable. Prefer the 125 captions whose final build is
  unstable (they have NO pair yet). prefix = first prefix_len bricks; rejected = the rest of that attempt.
- Training captions only. Never the 131 eval prompts (check uid against data/eval_dataset.json object_id).
- GT for these uids: box HF cache (llm_repair/gtfind.py pattern; East ~/pilot_llm/gtfind.py).

## Loop per case (4 independent plans in parallel; each loop max 3 rounds)
1. Part list: deepseek (text) turns the caption into parts + rough sizes ("armchair = seat + backrest + 2 armrests + 4 legs").
2. Plan: per layer keep / rects (as v2). Edit cap: changed cells ≤ 30% of the model build; otherwise reject the plan.
3. Code: tile → holefill → connectivity. (Gurobi only on finalists, batched.)
4. Render 2 angles → deepseek-flash vision, TWO separate calls:
   a. BLIND: image only, "What object is this? Name it and its parts." (no caption, no plan; avoids self-confirmation)
   b. CHECK: image + caption + part list: "Does it match? List mismatches. Answer JSON {match: bool, issues: [...]}".
   Set max_tokens high enough for the reasoning model and read the final content (v2 lost 9/10 judge outputs).
5. If not matched (blind name ≠ caption object, or match=false): send issues back to step 2, next round.
6. GT handling: the LLM may set {"gt_ignored": true, "reason": "..."} if GT does not fit the caption or is too uneven.
   Log it. Even then keep a size cap: height ≤ max(GT height, model build height) + 2.

## Final filters (all must pass)
Gurobi stable tol 0; edit ≤ 30%; blind name matches caption object; CLIP(repair) ≥ CLIP(model build); small-brick share
within ±10 pp of the rejected (avoid a brick-size shortcut); ≤ 2 pairs per caption; drop near-duplicates (cell Jaccard > 0.8).

## Score to pick among the 4 plans
CLIP (weight 2) + flatness (1) − size deviation (1) − edit size (1).

## Output
diag_1130/repair_v3/ (json per case incl. all rounds, judge texts, gt_ignored flags), S_v3_compare.png
(caption | GT | model build | repair | blind answer | rounds used | Gurobi). Report: yield, how often GT was ignored,
avg rounds, wall time, API cost.
