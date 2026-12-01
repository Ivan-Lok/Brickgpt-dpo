# BrickGPT DPO — Team Update & Poster Kit

Updated Dec 1, 2026, ~6 PM ET · Ivan · Live doc (comments welcome): https://claude.ai/artifact/UtY7QAeysSfzeH2PqDyqez

This file is self-contained: every number, figure and example you need to build the poster is in this file or in `docs/img/`. All figures are poster-ready JPGs (≤150 KB each). Numbers are on **dev131** (131 held-out chair/table captions, one sample per caption, rollback OFF) unless marked.

## Contents

0. [TL;DR and deadline](#0-tldr-and-deadline)
1. [Poster kit: panel by panel](#1-poster-kit-panel-by-panel)
2. [Results tables](#2-results-tables)
3. [Analysis: why stability DPO makes builds solid](#3-analysis-why-stability-dpo-makes-builds-solid)
4. [Example gallery (every model, good / random / failure)](#4-example-gallery)
5. [Storyline, caveats, prior work](#5-storyline-caveats-prior-work)
6. [Course requirements and gaps](#6-course-requirements-and-gaps)
7. [Next steps to the freeze](#7-next-steps-to-the-freeze)

---

## 0. TL;DR and deadline

Prefix-DPO (DPO on BrickGPT's own rollback prefixes) is our working method: Stable@1 goes **.137 (SFT) → .443 (ep2) → .618 (ep4)** with CLIPScore unchanged. Every add-on since then (FVB, fill-balanced, stab-h2, RFT-nd) bought stability either by densifying builds or, for RFT-nd, by collapsing chairs onto one template.

- **Headline:** 3–4.5× single-pass stability over BrickGPT SFT, rollback off, same CLIP.
- **Main analysis finding:** stability-only preference labels are confounded with density; DPO learns "same number of bricks, ~30% bigger, legs merge".
- **Caveat:** ep4 vs ep2 is n.s. once dense builds are excluded (p=.27). On a second new dev set (dev2, 130 captions) ep2 = .354.
- **Must cite** F25 10-423 "BrickDPO" (near-identical rollback→DPO on cars).

**Deadline check (please confirm today):** the handout says "Final Poster PDF Submission – due Wednesday, November 2nd, 11:59pm". That is a typo; most likely **Wed Dec 2, 11:59 PM**, i.e. before our Thu 23:59 data freeze. Presentation: Fri Dec 4, 6:50–10:00 PM, 9 min talk + 3 min Q&A, everyone presents. Final executive summary (5–6 pages): Dec 10.

---

## 1. Poster kit: panel by panel

Format (handout §2.4): course template, 3×1 header + 3×3 grid of slides. Below is a suggested fill for each slot, with the figure and the key numbers to put on it.

### Header
- **Title (pick one):** *Distilling Rollback into the Policy: Preference Optimization for Stable Brick Generation* · *Stable in One Pass: Rollback-Prefix DPO for BrickGPT*
- **Authors:** Megha Narayanan, Elwin Li, Ivan Lok · 10-423/623 Generative AI, CMU, Fall 2026 · Group # (to fill)
- **Takeaway banner:** *DPO on BrickGPT's own rollback events lifts single-pass stability from 14% to 44–62% with rollback turned off, and reveals a density shortcut that stability-only labels teach.*

### Panel 1 — Motivation & task
- BrickGPT (Pun et al. 2025): Llama-3.2-1B fine-tuned on StableText2Brick, generates bricks as text `hxw (x,y,z)` on a 20×20 grid.
- Stability is enforced only at **inference**: rejection sampling for invalid bricks + physics-aware **rollback** (Gurobi solve, cut back to before the first unstable brick, regenerate).
- **The policy itself is unstable:** rollback OFF → only **13.7%** of chair/table builds are stable (Stable@1).
- **Question:** can rollback be distilled into the policy so it is stable in **one pass**?

### Panel 2 — Related work (≥8 papers, short narrative)
BrickGPT (base model + rollback) · **BrickDPO (F25 10-423 project; rollback→DPO on cars, rollback ON; must cite)** · DPO (Rafailov et al. 2023) · RPO / NLL-regularized DPO · rejection-sampling fine-tuning (RFT / STaR-style) · Rollback-Free (2605.06947, RL without rollback) · LEGO PVPO (2606.07602) · BrickWright (validator loop) · DSG (Davidsonian Scene Graph, fidelity checklist) · CLIPScore. **Our difference vs BrickDPO:** furniture, rollback-OFF single-pass metric, prefix vs local pairs, density analysis, VLM fidelity check.

### Panel 3 — Method (figure)
![Pipeline](docs/img/P3_pipeline.jpg)
*Fig. 1. Rollback-prefix DPO. BrickGPT samples a build; when Gurobi finds it unstable, rollback cuts it back. The shared prefix P plus (stable continuation, rolled-back continuation) is a DPO pair. Training: LoRA, β=0.1, NLL on chosen (rpo_alpha 1.0); ep2 = 2 epochs, ep4 = 4 epochs on the same pairs. Eval: rollback OFF.*

### Panel 4 — Setup & metrics
| Item | Value |
| --- | --- |
| Base model | BrickGPT SFT (Llama-3.2-1B), LoRA |
| Categories | chairs + tables (StableText2Brick) |
| Dev sets | dev131 (51 chairs / 80 tables); dev2 = 130 new captions (50 / 80), zero overlap |
| Final test | fresh test, 200 captions (78 chairs / 122 tables), run **once** Thu |
| Stable@1 | first sample stable under Gurobi, tol 0 (upstream check) and tol 1e-6 |
| Dense | build fill (voxels / bbox) > GT fill + 0.1; GT fill = .320 |
| S&ND | stable AND not dense, over all 131 |
| Fidelity | CLIPScore (Cycles renders); DSG checklist answered by VLM (DeepSeek; Gemini 2nd judge) |
| Hardware | 2× AWS g5.2xlarge (NVIDIA A10G 24 GB); ~$160 spent so far |

### Panel 5 — Main result (figure + table)
![Stable@1 bars](docs/img/P1_stable_bars.jpg)
*Fig. 2. Stable@1 on dev131 with 95% Wilson CIs. Dark blue = tol 0, light blue = tol 1e-6, green = stable and not dense. Prefix-DPO ep2 and ep4 beat SFT by a wide margin (non-overlapping CIs). Add-on arms reach ep4-level Stable@1 but lower S&ND (except RFT-nd, see Fig. 6).*

| Model | Stable@1 tol0 / 1e-6 | S&ND | CLIPScore | DSG (DeepSeek) | dense |
| --- | --- | --- | --- | --- | --- |
| GT | – | – | .333 | .900 | – |
| BrickGPT SFT | .137 / .160 | .099 | – | .804 | 13% |
| **Prefix-DPO ep2** | **.443 / .489** | .359 | .327 | .763 | 24% |
| **Prefix-DPO ep4** | **.618 / .626** | .420 | .324 | .722 | 31% |

### Panel 6 — Examples

**Showcase (use these for "it works"):**

![Showcase chairs](docs/img/S1_showcase_chairs.jpg)
![Showcase tables](docs/img/S2_showcase_tables.jpg)
*Fig. 3a–b. Success cases: SFT falls over (floating bricks), while prefix-DPO ep2 and ep4 build the described object and it stands. Selection rule (state it if asked): SFT unstable, ep2 AND ep4 both stable, not dense, size within 0.7–1.4× GT, DSG ≥ .75; ranked by voxel IoU with GT. All 8 captions in dev131 that pass this strict rule are shown, so these are curated best cases, not typical ones (typical ones: Fig. 3 below and §4).*

![Same caption, every model](docs/img/G0a_all_models.jpg)
*Fig. 3. Same dev131 caption, every model (random captions). SFT builds fall over (red, floating bricks); DPO ep2/ep4 build the same object and stand. Labels give bricks, height, fill, DSG.* A second set: `docs/img/G0b_all_models.jpg`. A hand-picked "good cases" grid with Cycles renders: `docs/img/figA_good_cases.jpg`.

### Panel 7 — Analysis: the big-brick shortcut
![Stability vs density](docs/img/P2_stability_vs_density.jpg)
![Per-brick stats](docs/img/P4_perbrick.jpg)
*Fig. 4. Left: Stable@1 vs dense rate. The prefix-DPO dose curve (green) moves up with mild densification; add-on arms (orange) move right. Right: what "denser" means — fill up, mean brick area up (~30%), 1×1 share down, table legs merge (components per layer 3.1 → 2.4).*

Key numbers: in 190 FVB train pairs, chosen is denser than rejected in **116 vs 52** (sign p≈1e-6); balancing fill per pair only drops dense rate 58% → 52%. CLIP *rises* for the densified arms (+.005/+.007) while DSG drops: CLIP does not see it.

### Panel 8 — What didn't work (and why)
Use the compact negative-results table in §2 plus Fig. 6 (mode collapse) and one densified example (`docs/img/figC_fvb_densified.jpg`). Failure modes of ep2: 51% of builds have floating parts, 199/232 floating components are **single stray bricks**; only ~4.6% are real structural collapse.

![RFT mode collapse](docs/img/P5_rft_mode_collapse.jpg)
*Fig. 6. RFT-nd v3_hi (SFT on ep2's own stable, non-dense builds) reaches Stable@1 .595 with low density, but **32/51 chairs are near-copies of one build** (voxel IoU > 0.8; ep2: 9/51). All 32 are stable, so most of its chair gain is template collapse, not learned stability.*

### Panel 9 — Limitations, future work, AI use & human work
- **Limitations:** single seed; epochs picked on dev131 (ep2→ep4 is a dose curve); DSG judge not human-validated; densification / proportion not solved; furniture only.
- **Future work:** support-state tags in the sequence (model loses track of which hanging bricks need a tie), proportion/category prior in the reward, delayed rejection of stray bricks at decode time, GRPO with stability + fill reward.
- **AI use & human work (required, 5 items):** which parts used AI, which tools (Claude, DeepSeek, Gemini as judges), how, what humans did, how we verified (Gurobi labels, re-runs, red-team reviews, eyeballing renders). Draft from `AI_USE_LOG.md` — **not written yet**.

---

## 2. Results tables

**All arms (dev131, single seed).** Every arm after ep2 starts from ep2.

| Model | Stable@1 tol0 / 1e-6 | S&ND tol0 | CLIPScore | DSG DeepSeek / Gemini | fill / dense | Note |
| --- | --- | --- | --- | --- | --- | --- |
| GT | – | – | .333 | .900 / – | .320 / – | |
| BrickGPT SFT | .137 / .160 | .099 | – | .804 / – | .280 / 13% | baseline |
| **Prefix-DPO ep2** | **.443 / .489** | .359 | .327 | .763 / .688 | .328 / 24% | main model |
| **Prefix-DPO ep4** | **.618 / .626** | .420 (n.s. vs ep2, p=.27) | .324 | .722 / – | .361 / 31% | dose curve |
| FVB (first-violation branching) | .603 / .702 | .267 | .332 | .706 / .609 | .472 / 58% | densifies |
| FVB fill-balanced pairs | .595 / .679 | .290 | .334 | .730 / .643 | .448 / 52% | still densifies |
| stab-h2 (stability-only labels) | .458 / .550 | .183 (worse, p=.0008) | – | .706 / .629 | .454 / 58% | densifies |
| RFT-nd v3_hi (SFT on own stable non-dense builds) | .595 / .702 | .458 | – | pending | .312 / 24% | chair template collapse (32/51); repeated layers .56 vs .27; median height 18 vs 14 |

ep4 vs ep2 Stable@1 p=.0008; CLIP −.003 and DINO −.004 (n.s.). Epochs were picked on dev131.

**dev2 (130 new captions):** ep2 Stable@1 .354 / .369, S&ND .292, dense 21.5%. Lower than dev131, so dev131 numbers are optimistic.

**Per-category (dev131, Stable@1 tol0):** ep2 chairs .490 / tables .412. RFT-nd v3_hi chairs 43/51 = .843 (32 of them one template) / tables ≈ .44.

**Negative results.**

| Idea | Result | Takeaway |
| --- | --- | --- |
| Local 5-brick pairs (local_m5) | .389 | Prefix pairs > local pairs |
| Guard-SFT (teach self-repair) | ~90% wrong targets; fixed sft_support .214 (n.s. vs SFT) | Synthetic repair targets get memorized |
| On-policy DPO (118 pairs) | no gain | Underdosed |
| Best-of-N re-rank DPO (bonA / noE / noE×2) | .420 / .443 / .237 | Teaches "shorter", not "stabler" |
| LLM repair of unstable builds | stopped | Copies GT or drifts off-caption |
| Arm A (delete floating bricks in targets) | DSG .673 | Hurts fidelity |
| Shape-filtered prefix pairs (ep8) | .496, worse IoU | No help |
| FVB / fill-balanced / stab-h2 | see table | Stability via densification |
| RFT-nd v3_hi | see table | Stability via chair template collapse |
| Fidelity-DPO between stable siblings | not run | Only 17% of cuts give reliable pairs; DSG test-retest SD .172 |
| Shape / scan cuts for FVB | 1/6 captions, 31% yield | No usable pairs |

---

## 3. Analysis: why stability DPO makes builds solid

1. **Labels are confounded with density.** In 190 FVB train pairs, chosen is denser in 116 vs 52 (p≈1e-6). Same brick count and height: chosen = same bricks packed tighter.
2. **Pair-level fill balancing does not fix it.** 128 fill-balanced pairs still give 52% dense builds (58% unbalanced, 24% ep2).
3. **Per brick** (Fig. 4 right): mean brick area 5.4 (ep2) → 7.0–7.1 (FVB arms), 1×1 share .11 → .05, table leg components 3.1 → 2.4–2.6 (legs merge), legs shorter. Hypothesis: DPO learns a zone-agnostic local rule "big brick, fully supported".
4. **Failure modes:** 51% of ep2 builds have floating parts; 199/232 floating components are single stray bricks; ~4.6% real collapse. ep2 places hanging bricks at the GT rate (11.3% vs 10.5%) but ties back only 81% of them.
5. **RFT-nd avoids density but collapses diversity:** 32/51 chairs one template, 26/51 chair outputs exact text duplicates (ep2: 8); repeated-layer rate .56 vs .27.
6. **Metric caveats:** tol artifact (21/36 idx-0 "unstable" builds are stable at 1e-6 → report both tols); CLIP hides densification; DSG noisy (test-retest SD .172) and not human-validated; held-out pair accuracy is a weak proxy (~60% ceiling).

---

## 4. Example gallery

Each sheet: 2 good, 2 random, 2 typical failures for one model, shown as GT | reference model | this model. Labels: STABLE / stable@1e-6 only / UNSTABLE (n floating or collapse), bricks, height, fill, DENSE flag, table leg components, repeated-layer rate if > .5, DSG (DeepSeek).

**Same caption, every model (set 2):**
![All models 2](docs/img/G0b_all_models.jpg)

**BrickGPT SFT** — mostly floating stray bricks.
![SFT](docs/img/G1_sft.jpg)

**Prefix-DPO ep2** — main model.
![ep2](docs/img/G2_ep2.jpg)

**Prefix-DPO ep4** — more stable; failures are densified / runaway builds.
![ep4](docs/img/G3_ep4.jpg)

**FVB** — stable by turning open tables into blocks.
![FVB](docs/img/G4_fvb.jpg)

**FVB fill-balanced** — legs merge, still dense.
![fill-bal](docs/img/G5_fill.jpg)

**RFT-nd v3_hi** — repeated layers, tall builds, leg-only stacks.
![RFT](docs/img/G6_rft.jpg)

**Cycles-render grids (older, nicer renders):** good cases `docs/img/figA_good_cases.jpg`; failures and blocky ep4 `docs/img/figB_failures_blocky.jpg`; FVB densification `docs/img/figC_fvb_densified.jpg`.

![Good cases (Cycles)](docs/img/figA_good_cases.jpg)
![Failures (Cycles)](docs/img/figB_failures_blocky.jpg)
![FVB densified](docs/img/figC_fvb_densified.jpg)

---

## 5. Storyline, caveats, prior work

**One-line claim:** BrickGPT's own rollback events are free preference data; DPO on rollback prefixes lifts single-pass Stable@1 from .137 to .443 (ep2) / .618 (ep4) with CLIPScore unchanged, and the main side effect, densification, is a measurable shortcut we characterize.

- Headline metrics: Stable@1 (both tols) + CLIPScore, as in the BrickGPT paper. DSG as a secondary fidelity check, shown with its cost.
- Ivan's framing: proportion/thickness is a separate, next problem; on a 20×20 grid exact proportions are hard anyway.
- Second contribution: "stability-only labels teach a big-brick shortcut" (4 arms), plus "self-distillation avoids it only by template collapse".

**Caveats (state them):** ep4 vs ep2 n.s. after excluding dense builds (p=.27) → safe claim is ep2 vs SFT; DSG fidelity cost SFT .804 → ep4 .722 (p=.016); dev2 ep2 .354; single seed; final numbers only from the fresh test.

**Prior work:** F25 10-423 "BrickDPO": rollback→DPO on cars, prefix in prompt, 3.4k pairs, regenerations 9.24→3.92 with rollback ON. Do not claim "first".

---

## 6. Course requirements and gaps

**Poster rubric** (7-point unless noted): Motivation (task, data, metrics, related work) · Methods · Results (reasonable, explained, errors analyzed) · AI Use & Human Work · Aesthetic & Organization · Clarity · length (2-pt) · everyone contributed (2-pt) · Q&A.

| Gap | Rubric / handout item | Fix | Owner (proposed) |
| --- | --- | --- | --- |
| PDF maybe due Wed Dec 2 | Handout §2.4 | Confirm on Piazza / Phigrade today | Megha |
| AI-use + human-work disclosure | AI Use & Human Work | Write 5 items (tools, uses, human parts, verification) | Ivan |
| DSG not human-validated | Results | Blind-label 60 pairs, or label DSG "unvalidated" | Elwin + Ivan |
| SFT CLIPScore missing | Results | From existing renders | Elwin |
| Replication of BrickGPT baseline | Handout §1 | One line: our SFT Stable@1 vs paper, same sampler | Megha |
| Group number | Phigrade file name `{GROUP NUMBER} - {PROJECT TITLE}` | Look up | anyone |
| 9-min talk by all three | length / all contributed / Q&A | Split panels 1–3 / 4–6 / 7–9; rehearse once | all |

Method figure: done (Fig. 1). Final executive summary (Dec 10) additionally needs Code Overview with line numbers, hours table, Research Log (§2 negative results), compute (GPU-hours, $, plan for extra $450 / $1,000).

---

## 7. Next steps to the freeze

Default submission: prefix-DPO (ep2 main, ep4 as dose curve, dense-corrected numbers).

| When (ET) | Item | Owner | Status |
| --- | --- | --- | --- |
| Tue night → Wed 08:00 | Overnight harvest with SFT + original rollback pipeline on new captions | Ivan (boxes) | planned |
| Wed 12:00 → 18:00 | prefix_big: ep2 recipe from SFT on the bigger pair set, 36 / 72 steps (tests whether density comes from the small pair set or from the stability signal) | Ivan | planned |
| Wed | Poster PDF if due Wed 23:59 (dev131 numbers) | all | to confirm |
| Wed 23:00 | Lock fresh-test model list: SFT, ep2, ep4 (+ prefix_big if it passes the density guard, + seed 2) | team | decision |
| Thu afternoon | Fresh test, once (200 captions) | Elwin (eval), Ivan (GPU) | scheduled |
| Thu evening | Seed 2 (Ivan decides) | Ivan | open |
| Fri 6:50 PM | Poster session; Ivan prints | all | |

**Decisions for the team:** headline metrics · lead with the "big-brick shortcut" analysis as a second contribution · FVB in fresh test or only in the negative table · seed 2.

_Figures generated by `docs/scripts/` (gallery.py, poster_figs.py, collapse.py) from the per-sample eval outputs; numbers in `docs/scripts/*.json`. AI-generated draft (Claude), compiled from the team's experiment logs; verify before quoting._
