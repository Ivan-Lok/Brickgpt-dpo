# Final measurements for the report (dev131): Stable@1, CLIP, DINOv2, DSG

AI-generated (Claude, 2026-12-09; see `AI_USE_LOG.md`). Everything in this folder is reproducible offline with
`python results/final_measurements/make_final_table.py` (numpy only), which writes:

- **`final_table.md`**: the main table (all / chairs / tables), plus paired tests. **Use this for the report.**
- `final_table.csv`: the same numbers in long format (subset, model, metric, n, mean, 95% CI).
- `per_caption.csv`: one row per (model, caption) with every metric, for plots or extra tests.

## Headline (dev131, n = 131 captions; one sample per caption, seed 42, rollback OFF)

| model | Stable@1 tol0 / 1e-6 | CLIP ↑ | DSG DeepSeek ↑ | DSG Gemini ↑ |
|---|---|---|---|---|
| GT (dataset build) | – | .3332 | .904 | .860 |
| SFT (BrickGPT) | .137 / .160 | .3221 | .849 | .698 |
| prefix-DPO ep2 (36 steps) | .443 / .489 | .3270 | .780 | .700 |
| prefix-DPO ep4 (72 steps) | .618 / .626 | .3244 | .769 | .670 |
| LD-DPO 36 | .527 / .595 | .3295 | .754 | .636 |
| **LD-DPO 72 (main)** | **.702 / .756** | .3269 | .712 | .622 |
| M2-72 (multi-category pairs, exploratory) | .695 / .779 | .3297 | .697 | .621 |

Paired, LD-DPO 72 vs SFT: Stable@1 +.565 (77 vs 3 captions flipped, McNemar p = 1e-19); CLIP +.0048 (p = .03);
DSG DeepSeek −.137 (p < 5e-5); DSG Gemini −.076 (p = .03). Full CIs and other pairs in `final_table.md`.

**Reading.** DPO on rollback pairs raises Stable@1 a lot. CLIP does not move (all models within ~0.01 of each
other, every DPO model slightly *above* SFT), so CLIP alone would say there is no cost. The DSG checklist, which
asks about the parts named in the caption (armrests, round top, shelf...), shows a real fidelity cost that grows
with the DPO dose (ep2 < ep4 < LD-72), mostly on tables; both judges agree on the direction. On chairs fidelity
stays close to SFT. M2-72 ties LD-72 on everything.

## Metric definitions

- **Stable@1**: the first sample is Gurobi-stable (BrickGPT stability analysis) at force tolerance 0 / 1e-6.
  From each run's `failures.json` (copied to `stability/`).
- **CLIP**: CLIPScore = max(cos(image, text), 0), openai-clip ViT-B/32, text `"A LEGO model of: <caption>"`, on a
  Cycles render (64 samples + OpenImageDenoise, 512x512), as in BrickGPT's evaluation code. **DINOv2 vs GT**:
  (cos(build render, GT render) + 1) / 2 with facebook/dinov2-base. Code: `clip_eval/metrics.py`,
  `clip_eval/render_all.py`. Builds with collisions are excluded (1 for M2-72). Raw: `clip/per_build.jsonl`.
- **DSG** (Davidsonian Scene Graph, Cho et al. 2024): an LLM (deepseek-chat) turns each caption into 3–7 yes/no
  questions with parent dependencies (`dsg/questions131.json`); a VLM answers them from a 2x2 grid of voxel
  views of the build; score = share of questions passed (a child only passes if its parent passes). Two judges:
  DeepSeek (deepseek-flash, thinking off) and Gemini (gemini-3.1-flash-lite, medium image resolution), temperature 0.
  Code: `dsg/gen_questions.py`, `dsg/views_txt.py`, `dsg/answer.py`, `dsg/gemini.py`. Raw: `dsg/deepseek/`, `dsg/gemini/`.
  "Q1 identity" = the first question ("Is this a chair/table?").

## Caveats (put these in the limitations)

- One sample per caption, one training seed per model. dev131 was also used to pick checkpoints, so it is a dev set,
  not a clean test set (the sealed fresh test set was never run).
- DSG judges were **not** validated against human labels. Judge agreement: Gemini test-retest κ .87; DeepSeek vs
  Gemini κ .65 per question, arm-level Spearman .92. DeepSeek has a yes-bias (scores GT .90, everything high), Gemini
  is stricter. Report both and only claim what both agree on.
- DeepSeek scores for GT and SFT come from an earlier run of the same judge and prompt (Dec 1); the same arm scored
  twice moved by ≤ .002 (ep2 .782 vs .780).
- LD-36 / LD-72 / M2-72 were sampled with our fast sampler (verified exact replay of the upstream sampler).
- No CLIP/DSG on the multi-category dev set (devcat, 201 captions): those builds were never rendered.

## Provenance

| file | what | made |
|---|---|---|
| `clip/` | official-definition CLIP/DINOv2 for GT, SFT, ep2, ep4, LD-36, LD-72, M2-72 | 2026-12-09 on East (CPU), one run; GT/SFT/ep2/ep4 reproduce the Nov 30 numbers to 4 decimals |
| `dsg/deepseek/full_grid_s0.jsonl` | DeepSeek DSG for GT, SFT (+ other arms not in the report) | 2026-12-01 |
| `dsg/deepseek/*_grid_s0.jsonl` | DeepSeek DSG per model | 2026-12-01/02; M2-72 2026-12-09 |
| `dsg/gemini/` | Gemini DSG per model; `final_dec9_*` = GT, SFT, M2-72 | 2026-12-01/02; 2026-12-09 |
| `stability/failures_*.json` | Stable@1 labels per build | eval runs (dev131) |

Renders were checked against the eval builds before scoring (same brick count for 131/131 builds of every model).
API cost of the Dec 9 additions: DeepSeek $0.06, Gemini $0.10.
