# LLM-guided repair of failed builds: negative result (2026-11-30, stopped)

AI-generated summary (Claude); pipeline code also AI-generated, declare in AI_USE_LOG.

## Idea
Turn unstable BrickGPT builds into DPO "chosen" examples: keep the model's stable prefix, have an LLM
(DeepSeek) plan the rest per layer as rectangles, tile them with bricks in code, accept only builds that pass
connectivity, Gurobi stability (tol 0) and a vision check (DeepSeek-flash).

## What we tried
| version | LLM input | result |
|---|---|---|
| v2 (10 cases) | caption + GT stats + per-layer ASCII, vision judge notes | 5/10 usable; stable ones were often off-caption (solid boxes, staircases) |
| v3 (10 cases, closed loop render→check→fix) | + part list, blind + check vision | prefix bug (prefix_len=None) → full rebuilds (51–98% edit); GT ignored in 21/40 loops; template copied from prompt example; 2/10 kept |
| v4 (30 cases) | GT aligned to model coords, side-by-side grids, GT rect lists, 3 in-context repairs, prefix locked in code, multiple-choice vision incl. caption keywords | 11/30 stable + on-caption, but GT-IoU .88–.98 and only ~30% of the model's own cells kept |

## Finding
The LLM never produced a *small, on-policy repair*. It either
- **copies the GT** (when told to follow GT; v4 successes), which a deterministic GT splice does without an LLM and
  is off-policy relative to the model's own builds; or
- **goes off-caption** (when edits are limited or GT is only a loose reference; v2/v3): solid boxes, generic
  template chairs, missing legs/keywords.

Other failure source: the locked stable prefix is often already wrong (e.g. 80/82 or 98/102 bricks), so no
continuation can fix it.

Text-only LLMs (and the reasoning model with vision) are weak at 3D voxel layout from ASCII grids; vision checks with
a cheap VLM are noisy. Conclusion: dropped in favour of best-of-N DPO.

## Practical notes (DeepSeek API)
- deepseek-chat = reliable JSON planner; deepseek-v4-pro spent 16k reasoning tokens without answering.
- deepseek-flash has vision; `{"thinking":{"type":"disabled"}}` → ~1 s one-letter answers; `reasoning_effort: low` → ~4 s,
  0/50 empty answers (default effort: 30–90 s, often empty).
- Cost of v4 pilots: 30 cases, ~630 calls, ~4.3M input tokens, ~16 min wall per 20 cases on West (CPU only).

## Files
- Code: `llm_repair/v4/` (v4.py, prompt_v4.py, render_v4.py, cases125_prefixfixed.json); runs in `llm_repair/v4/runs/{pilot10,pilot10_v2,pilot20}/res.json`
  (every prompt, raw answer, plan, metric, Gurobi and vision result). West copies: `~/brickgpt-project/runs/repair_v4/`.
- Figures: `diag_1130/S_v4_pilot10.png`, `S_v4_pilot10_v2.png`, `S_v4_pilot20.png`; older `S_v2_compare.png`, `S_v3_compare.png`.
- Earlier versions: `diag_1130/repair_v2/`, `diag_1130/repair_v3/` (PIPELINE_HANDOFF.md, transcripts/).
