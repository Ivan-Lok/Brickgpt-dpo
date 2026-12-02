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
8. [Talk track, discoveries, Q&A, context](#8-talk-track-discoveries-qa-context)

---

## 0. TL;DR and deadline

Prefix-DPO (DPO on BrickGPT's own rollback prefixes) is our working method: Stable@1 goes **.137 (SFT) → .443 (ep2) → .618 (ep4)** with CLIPScore unchanged. Every add-on since then (FVB, fill-balanced, stab-h2, RFT-nd) bought stability either by densifying builds or, for RFT-nd, by collapsing chairs onto one template.

- **Headline:** 3–4.5× single-pass stability over BrickGPT SFT, rollback off, same CLIP.
- **Main analysis finding:** stability-only preference labels are confounded with density; DPO learns "same number of bricks, ~30% bigger, legs merge".
- **Caveat:** ep4 vs ep2 is n.s. once dense builds are excluded (p=.27). On a second new dev set (dev2, 130 captions) ep2 = .354.
- **New (Dec 1 evening), generalization:** on dev2 (130 new captions, never used for any choice), FVB fill-balanced reaches Stable@1 **.623 / .662 vs ep2 .354 / .369** (p = 2e-5). It is the strongest Stable@1 arm and it holds on unseen captions; the trade-off is density (dense 52% vs 22%), so S&ND is n.s. (.315 vs .292). See §2 and D9.
- **New (Dec 1 night), LD-DPO:** same 284 prefix pairs and 36 steps as ep2, only adding TRL `ld_alpha=0.5` (length-desensitized DPO, suggested by our TA). dev131 Stable@1 **.527 / .595 vs ep2 .443 / .489** (p = .12 / .039), S&ND .435 / .473, dense unchanged (25%), no template collapse. Single seed, fast sampler, many arms tested tonight → treat as a positive trend, not a proven win. LD-72 vs ep4 pending. See §2, §3 item 8, D11.
- **Pair audit (answers the TA's length question):** in our 284 prefix pairs, chosen continuations average 57 bricks vs 71 for rejected; length alone predicts the label ~60% of the time.
- **Closed tonight:** GT-replay arms (mixing ground-truth builds into training) all lose to ep2 on dev2 (.238–.338 vs .354).
- **Two shortcuts:** DPO arms densify but keep shape diversity; RFT-nd keeps density normal but memorizes one chair (17 distinct chair shapes vs 30–40 for DPO arms). See §3 item 7.
- **New (Dec 2), multi-category:** M1 (470 multi-category pairs) and M2 (+284 chair/table) at 4 epochs do **not** beat LD-72 on devcat (201 prompts, 19 new categories): Stable@1 M1 .333/.502, M2 .368/.547 vs LD-72 .398/.612 (M1 p=.013 worse at 1e-6; M2 n.s.). At 72 steps the same data (M2-72) ties LD-72 (.639 vs .613, 194 prompts), so the loss is dose, not data. LD-72 transfers zero-shot (SFT .269 → .612); success examples in §4a of the update. Full write-up, eval outputs and renders: [UPDATE_DEC2_MULTICAT.md](UPDATE_DEC2_MULTICAT.md).
- **Must cite** F25 10-423 "BrickDPO" (near-identical rollback→DPO on cars).

**Presenting?** Start with [§8](#8-talk-track-discoveries-qa-context): glossary, 8 key discoveries with suggested wording, a 9-minute talk split, Q&A answers, rubric checklist.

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
| LD-DPO 36 (ep2 recipe + `ld_alpha=0.5`) | .527 / .595 (vs ep2 p = .12 / .039) | .435 (1e-6: .473) | – | pending | – / 25% | fast sampler; single seed; fewer, bigger bricks (n/GT .74, 1×1 .074); 33 / 65 distinct chair / table shapes (no collapse); LD-72 pending |
| **Prefix-DPO ep4** | **.618 / .626** | .420 (n.s. vs ep2, p=.27) | .324 | .722 / – | .361 / 31% | dose curve |
| FVB (first-violation branching) | .603 / .702 | .267 | .332 | .706 / .609 | .472 / 58% | densifies |
| FVB fill-balanced pairs | .595 / .679 | .290 | .334 | .730 / .643 | .448 / 52% | still densifies |
| stab-h2 (stability-only labels) | .458 / .550 | .183 (worse, p=.0008) | – | .706 / .629 | .454 / 58% | densifies |
| RFT-nd v3_hi (SFT on own stable non-dense builds) | .595 / .702 | .458 | – | pending | .312 / 24% | chair template collapse (32/51); repeated layers .56 vs .27; median height 18 vs 14 |

ep4 vs ep2 Stable@1 p=.0008; CLIP −.003 and DINO −.004 (n.s.). Epochs were picked on dev131.

**dev2 generalization check (130 new captions, never used for any choice; single seed).**

| Model | Stable@1 tol0 / 1e-6 | S&ND tol0 | fill (GT .340) | dense |
| --- | --- | --- | --- | --- |
| Prefix-DPO ep2 | .354 / .369 | .292 | – | 22% |
| **FVB fill-balanced** | **.623 / .662** (p = 2e-5 vs ep2) | .315 (n.s.) | .436 | 52% |
| RFT-nd v3_hi | running | | | |
| GT replay S@250 / S@full / M@50% / M@100% | .238 / .338 / .323 / .300 (tol0) | | | |
| ep4 | deferred | | | |

Reading: the dev131 pattern repeats on unseen captions. Fill-balanced is our strongest Stable@1 arm and the gain is not a dev131 artifact; the price is densification (dense rate 2.4× ep2), so the stable-and-not-dense rate does not improve. Present it as the "max stability" reference point next to ep2, not as the main model. ep2 itself is lower on dev2 (.354 vs .443), so dev131 numbers are optimistic in absolute terms.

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
| GT replay (mix ground-truth builds into SFT on own stable builds: S@250, S@full, M@50%, M@100%) | dev2 .238 / .338 / .323 / .300 vs ep2 .354 | Brings back the small-brick style (1×1 .14–.22) without the precision; tables keep stacking legs |
| Shape / scan cuts for FVB | 1/6 captions, 31% yield | No usable pairs |

---

## 3. Analysis: why stability DPO makes builds solid

1. **Labels are confounded with density.** In 190 FVB train pairs, chosen is denser in 116 vs 52 (p≈1e-6). Same brick count and height: chosen = same bricks packed tighter.
2. **Pair-level fill balancing does not fix it.** 128 fill-balanced pairs still give 52% dense builds (58% unbalanced, 24% ep2).
3. **Per brick** (Fig. 4 right): mean brick area 5.4 (ep2) → 7.0–7.1 (FVB arms), 1×1 share .11 → .05, table leg components 3.1 → 2.4–2.6 (legs merge), legs shorter. Hypothesis: DPO learns a zone-agnostic local rule "big brick, fully supported".
4. **Failure modes:** 51% of ep2 builds have floating parts; 199/232 floating components are single stray bricks; ~4.6% real collapse. ep2 places hanging bricks at the GT rate (11.3% vs 10.5%) but ties back only 81% of them.
5. **RFT-nd avoids density but collapses diversity:** 32/51 chairs one template, 26/51 chair outputs exact text duplicates (ep2: 8); repeated-layer rate .56 vs .27.
6. **Metric caveats:** tol artifact (21/36 idx-0 "unstable" builds are stable at 1e-6 → report both tols); CLIP hides densification; DSG noisy (test-retest SD .172) and not human-validated; held-out pair accuracy is a weak proxy (~60% ceiling).
7. **Two shortcuts, one lesson: DPO densifies, RFT memorizes.** Diversity on dev131 (voxel sets normalized in x/y, greedy clusters at IoU ≥ 0.8):

| Arm | chairs (51): clusters / largest / distinct texts | tables (80): clusters / largest |
| --- | --- | --- |
| GT | 50 / 2 / 51 | 78 / 2 |
| SFT | 41 / 4 / 49 | 64 / 6 |
| ep2 | 37 / 5 / 43 | 63 / 6 |
| ep4 | 30 / 9 / 37 | 64 / 6 |
| FVB | 35 / 6 / 44 | 64 / 8 |
| fill-bal | 36 / 5 / 42 | 67 / 4 |
| stab-h2 | 40 / 6 / 42 | 62 / 6 |
| **RFT-nd v3_hi** | **17 / 32 / 24** | 51 / 11 |

All DPO arms keep 30–40 distinct chair shapes (largest cluster 5–9). RFT-nd v3_hi has 17, and one cluster holds 32 of 51 chairs; 9/80 tables are four 2×2 legs stacked to the ceiling with no tabletop. Both training signals reward "stable", and each model finds the cheapest stable output it can: DPO (a contrastive, per-token signal) learns "bigger bricks"; RFT (imitating its own stable samples) learns "copy the one build that always stands". Excluding the collapsed outputs, RFT chairs are 15/23 stable vs ep2 10/23, tables 25/70 vs 28/70.

![Diversity](docs/img/P6_diversity.jpg)
*Fig. 7. Distinct chair shapes and largest near-copy cluster per arm (dev131).*

8. **The main pair set also carries a length bias, and removing it helps a little (so far).** Chosen continuations in the 284 prefix pairs average 57 bricks vs 71 for rejected; brick count alone predicts the label ~60% of the time. LD-DPO (TRL `ld_alpha=0.5`, down-weights the log-prob of tokens beyond the shorter response) on the same pairs and steps: Stable@1 .527 / .595 vs ep2 .443 / .489, dense unchanged (.252), no collapse. Mechanism was the opposite of our prediction: builds got *fewer and bigger* bricks (n/GT .85 → .74), and chair top-zone repeated layers went up (.412). Caveats: single seed, fast sampler, p = .039 only at tol 1e-6 and not corrected for the many arms tried tonight; LD may simply change the effective step size, so the real test is LD-72 vs ep4 (and ep3 .496). Gemini DSG −.064 (borderline).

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

---

## 8. Talk track, discoveries, Q&A, context

Everything in this section is a suggestion. Change the wording freely, but keep the numbers and the caveats as written: they are the ones we can defend.

### 8.1 Background you need before presenting (glossary)

| Term | One-line meaning | Why it matters for us |
| --- | --- | --- |
| BrickGPT | Llama-3.2-1B fine-tuned (SFT only, no RL) on StableText2Brick; writes one brick per line as `hxw (x,y,z)` on a 20×20 grid | Our baseline and starting checkpoint |
| Rejection sampling | At decode time, re-sample any brick that is out of bounds or overlaps | Kept ON in all our evals |
| Rollback | At decode time, run a physics check; if unstable, cut the build back to before the first unstable brick and regenerate | Turned OFF in eval, because we want the *policy* to be stable on its own |
| Gurobi stability check | Solves a force-balance problem per brick; "stable" = every brick can be held up | Gives free, exact labels; no human labelling |
| tol 0 / tol 1e-6 | Solver tolerance. tol 0 flags some builds unstable from numerical noise | We report both (see D7) |
| Prefix pair | Shared prefix P + chosen continuation (stable) + rejected continuation (the one rollback cut away) | Our training data: 284 pairs, all from the model's own samples |
| DPO | Direct Preference Optimization: raise log-prob of chosen vs rejected relative to a frozen reference; no reward model, no on-line sampling | Cheap, offline, fits a course budget |
| β = 0.1, NLL on chosen | DPO temperature; extra likelihood term on chosen (RPO-style) to avoid likelihood collapse | Our recipe; LoRA |
| ep2 / ep4 | Same recipe trained 2 or 4 epochs | ep2 = main model, ep4 = dose curve |
| Stable@1 | One sample per caption, rollback OFF, fraction stable | Headline metric |
| dense | fill (voxels / bounding-box volume) > GT fill + 0.1 | Catches "solid block" outputs |
| S&ND | Stable AND not dense | Our honest stability number |
| CLIPScore | Render-to-caption similarity, as in the BrickGPT paper | Headline fidelity metric; blind to density |
| DSG | VLM answers a caption-derived yes/no checklist (DeepSeek; Gemini as second judge) | Secondary, noisy, not human-validated |
| dev131 / dev2 / fresh test | 131 held-out captions (used for all choices) / 130 new captions (one check) / ≥150 unseen captions, run once Thu | Explains why dev131 numbers are optimistic |
| Wilson CI | Confidence interval for a proportion that behaves well at small n | Error bars on Fig. 2 |

### 8.2 Key discoveries and how to say them

Each item: **claim** → evidence → suggested sentence. D1–D3 are the "it works" story; D4–D6 and D10 are the "what it learns" story; D9 is the generalization check; D7 is the "how to measure it" lesson.

**D1. The model's own rollbacks are free preference data, and DPO on them makes the policy itself stable.**
Evidence: Stable@1 .137 → .443 (ep2) → .618 (ep4), rollback off. Paired against SFT on the same captions, ep2 fixes 47 and breaks 7 (p = 2.3e-8). Shuffled-label control (same pairs, chosen/rejected randomized) = .191 (p = .30 vs SFT), so the gain comes from the labels, not from extra fine-tuning.
Say: *"We never label anything. Every time BrickGPT's rollback fires, it has already produced a stable and an unstable continuation of the same prefix. We turn that into a DPO pair. 284 pairs lift single-pass stability about 3×, and a shuffled-label control shows the gain is from the preference signal, not from more training."*

**D2. Stability improves without simply shrinking or degrading the build.**
Evidence: length-adjusted odds ratio for stability ≈ 4.8 (ep2 vs SFT), so it is not just "shorter builds are easier". Voxel IoU with GT rises .173 → .207 (p = 6e-4). CLIPScore unchanged (ep2 .327, ep4 .324; GT .333).
Say: *"A cheap way to be stable is to build less. We controlled for length: the odds of a stable build are still ~5× higher. Overlap with the ground-truth shape actually goes up, and CLIP doesn't move."*

**D3. Most remaining failures are stray single bricks, not collapses.**
Evidence: builds with floating parts 83% (SFT) → 51% (ep2); floating bricks per build 11.2 → 2.3; 199 of 232 floating components in ep2 are a single brick; real collapse ≈ 5%. ep2 places overhanging bricks at the GT rate (11.3% vs 10.5%) but ties back only 81% of them.
Say: *"After DPO, what's left is mostly one stray brick that nothing holds up. The model still dares to build overhangs as often as the dataset does; it just forgets to tie some of them back."*
Use for: Results panel (error analysis is explicitly in the rubric) and Future work (support-state tags).

**D4. Stability-only labels teach a "big-brick" shortcut (our second contribution).**
Evidence: in 190 branching (FVB) pairs, chosen is denser in 116 vs 52 (p ≈ 1e-6). Same brick count, but mean brick area 5.4 → 7.0, 1×1 share .11 → .05, table-leg components 3.1 → 2.4 (legs merge). Four separate arms (FVB, fill-balanced, stab-h2, ep4) all show it; dense rate rises from 13% (SFT) to 52–58%.
Say: *"When the only signal is 'stable vs not', the easiest stable build is a solid one. DPO learns a local rule: use bigger bricks, sit them on full support. It's the brick version of length exploitation in RLHF: the reward is right, the shortcut is cheap."*
Point at: Fig. 3 (stability vs density) and Fig. 4 (per-brick stats).

**D5. Balancing density at the pair level does not remove the shortcut.**
Evidence: 128 fill-balanced pairs still give 52% dense builds (58% unbalanced, 24% ep2).
Say: *"We tried the obvious fix, pick pairs where chosen and rejected have the same fill. It barely helps, so the shortcut is in the per-brick choices, not in the pair-level statistics."*

**D6. Self-distillation (RFT) avoids density but collapses diversity.**
Evidence: RFT-nd (SFT on ep2's own stable, non-dense builds): Stable@1 .595, dense 24%, S&ND .458 (best). But 32/51 chairs are near-copies of one build (IoU > 0.8; ep2 9/51), 26/51 chair outputs are exact text duplicates (ep2 8), all 32 copies stable.
Say: *"The best-looking number on the table is a trap: most chairs are the same chair. That's why we report diversity next to stability."*
Point at: Fig. 6.

**D7. Measurement lessons (useful for anyone working on brick generation).**
- tol 0 is noisy: 41% of "unstable" builds at tol 0 restart from an empty prefix; at tol 1e-6 empty-prefix rollbacks drop from 84 to 7 of 940. → Report both tolerances.
- CLIPScore does not see density: FVB has CLIP .332 with 58% dense builds. → Report fill / dense rate.
- DSG is noisy: test-retest SD .172, not human-validated. → Secondary only.
- dev131 was used for every choice; on dev2, ep2 = .354. → Final numbers only from the fresh test.
Say: *"Half of our learning was about measurement. CLIP alone would have told us the densified models are great."*

**D9. The stability gain generalizes to unseen captions (dev2).**
Evidence: on 130 new captions never used for any decision, FVB fill-balanced Stable@1 .623 / .662 vs ep2 .354 / .369 (p = 2e-5). Dense 52% vs 22% (fill .436 vs GT .340); S&ND .315 vs .292, n.s.
Say: *"We re-checked on 130 captions we had never looked at. Our strongest arm still almost doubles ep2's single-pass stability, so it's not overfitting to our dev set. But the pattern also repeats: the extra stability comes with denser builds."*

**D10. Two shortcuts: DPO densifies, RFT memorizes.**
Evidence: DPO arms keep 30–40 distinct chair shapes (GT 50, SFT 41); RFT-nd has 17, with 32/51 chairs in one cluster. See §3 item 7 and Fig. 7.
Say: *"Any 'be stable' signal gets gamed by the cheapest stable output. DPO's cheapest move is bigger bricks; self-distillation's cheapest move is copying one chair that always stands. Next step is a signal that rewards stability and penalizes both."*

**D11. Our own pairs had a length bias; a one-flag fix (LD-DPO) is a promising trend.**
Evidence: chosen 57 vs rejected 71 bricks; length alone ~60% predictive. LD-DPO 36 steps: .527 / .595 vs ep2 .443 / .489 (p = .12 / .039), dense unchanged, no collapse. Single seed; LD-72 vs ep4 pending.
Say: *"Our TA asked whether DPO was just learning 'shorter'. We checked: in our pairs the stable continuation is about 20% shorter, and length alone predicts the label 60% of the time. Turning on length-desensitized DPO, same data and steps, gave a further gain without more densification. It's one seed, so we call it a trend."*

**D8. "Blocking is not repairing."**
Evidence: a support guard at decode time (block obviously unsupported bricks): SFT .137 → .183, ep2 .443 → .466; guard-SFT (teach self-repair with synthetic targets) failed because ~90% of synthetic targets were wrong and got memorized.
Say (only if asked or in Panel 8): *"Stopping bad bricks at decode time helps a little; teaching the model to repair needs real repair data, which we don't have."*

### 8.3 Suggested 9-minute talk track (3 speakers × ~3 min)

Rubric points for "length" and "everyone contributed" are 2 points each: everyone must speak, and we must finish in 9:00. Rehearse once with a timer.

| Time | Speaker (proposed) | Panels | What to say (core lines) |
| --- | --- | --- | --- |
| 0:00–0:30 | Megha | Header | Title + one-sentence takeaway: *"BrickGPT only builds stable LEGO because it checks and rolls back at inference. We teach the model itself to be stable, using its own rollbacks as training data."* |
| 0:30–1:30 | Megha | 1 Motivation | BrickGPT pipeline; rollback costs a solver call and a regeneration every time; with rollback off only 13.7% of chairs/tables stand. Question: *can the policy learn what rollback knows?* |
| 1:30–2:15 | Megha | 2 Related work | BrickGPT (baseline), DPO / RPO (method), Step-DPO (prefix-level preferences), F25 BrickDPO (closest, cars, rollback ON). Our difference: single-pass with rollback OFF, chairs/tables, analysis of what is learned. |
| 2:15–3:00 | Megha → Elwin | 3 Method | Walk Fig. 1 left to right: sample → Gurobi → rollback event → prefix pair → DPO. Stress: no human labels, no reward model, 284 pairs. |
| 3:00–3:45 | Elwin | 4 Setup & metrics | dev131, one sample per caption, rollback off. Stable@1 at two tolerances, S&ND, CLIP, DSG, fill. Why each one exists (D7). |
| 3:45–5:00 | Elwin | 5 Main result | D1 + D2: .137 → .443 → .618, paired 47 vs 7, shuffled control .191, CLIP flat, IoU up. Then the honest line: ep4 vs ep2 is n.s. once dense builds are removed. |
| 5:00–6:00 | Elwin | 6 Examples | Showcase sheets: same caption, SFT falls, ep2 and ep4 stand and keep the shape. Then one failure (stray brick, D3). Say "curated" out loud. |
| 6:00–7:15 | Ivan | 7 Analysis | D4 + D5: big-brick shortcut, Fig. 3 and Fig. 4. One sentence on the RLHF length-exploitation analogy. |
| 7:15–8:00 | Ivan | 8 What didn't work / two shortcuts | Negative table in one breath; spend the time on D9 (dev2: strongest arm generalizes, densifies) and D10 (DPO densifies, RFT memorizes; Fig. 7). |
| 8:00–9:00 | Ivan | 9 Limitations + AI use | Single seed, dev used for choices, fresh test once; future work: support-state tags, density-aware reward. AI-use: 2 sentences (what AI did, what we did, how we verified). |

Transition lines that help the flow:
- 1 → 3: *"So the question is whether the policy can learn what rollback knows. Rollback already gives us the training signal."*
- 5 → 7: *"Stability goes up a lot. The interesting part is how the model got there."*
- 7 → 8: *"We tried four ways to get stability without density. Here's what happened."*

### 8.4 Anticipated Q&A (3 min; anyone can answer)

| Likely question | Short answer |
| --- | --- |
| Why not just keep rollback at inference? | Rollback works, but every firing is a solver call plus regeneration, and a policy that is wrong 86% of the time wastes most of that. A stable policy also helps settings where rollback isn't available (streaming, other physics checks). We keep rollback as a safety net, not a crutch. |
| Why DPO and not PPO / RL? | The original BrickGPT is SFT only. DPO is offline, needs no reward model and no online sampling, and our labels are pairwise by construction (stable vs rolled-back continuation of the same prefix). RL with a stability + fill reward (e.g. GRPO) is our future work. |
| How is this different from BrickDPO (F25)? | Same core idea, and we cite it. They: cars, prefix in prompt, 3.4k pairs, measured regenerations with rollback ON. We: chairs/tables, rollback OFF single-pass metric, 284 pairs, and an analysis of *what* the model learns (density shortcut, template collapse). |
| Isn't it just building smaller / shorter? | No. Length-adjusted odds ratio ≈ 4.8, and voxel IoU with GT goes up (.173 → .207, p = 6e-4). |
| Isn't it just building solid blocks? | Partly, and we measure it. That's why we report S&ND: ep2 S&ND .359 vs SFT .099, still 3.6×. ep4's extra gain over ep2 is mostly densification (n.s. after excluding dense, p = .27). |
| Why does CLIP not drop if builds get denser? | CLIP on renders mostly checks "is this a chair"; a slightly thicker chair is still a chair. That's a metric limitation, which is why we add fill and DSG. |
| You picked epochs on the same set you report? | Yes, so ep2 → ep4 is presented as a dose curve, not a tuned result. On a second dev set ep2 = .354, and the final numbers come from a fresh test run once (Thu). |
| Does it generalize beyond your dev set? | Yes for stability: on 130 unseen captions fill-balanced is .623 vs ep2 .354 (p = 2e-5). The density trade-off also repeats (52% vs 22% dense), so S&ND does not improve. A fresh test (run once) gives the final numbers. |
| Is DPO just learning 'shorter' from your pairs? (TA's question) | Possibly in part: in our 284 pairs chosen is 57 vs 71 bricks and length alone is ~60% predictive. Two checks: length-adjusted odds ratio ≈ 4.8 at eval, and LD-DPO (removes the length term) still improves Stable@1 (.527 vs .443, single seed). |
| Why not just self-distill on stable outputs (RFT)? | We did. It avoids density but memorizes: 32 of 51 chairs became one build. Every 'be stable' signal we tried found a shortcut (D10). |
| Only one seed? | Yes, compute-limited. Paired tests on the same captions; seed 2 is planned if time allows. |
| Why only chairs and tables? | They have legs, seats and overhangs, where instability actually happens, and one harvest covers both. Other categories are future work. |
| How do you know the stability labels are correct? | They come from the same Gurobi physics check BrickGPT uses. We report two solver tolerances because tol 0 flags some stable builds from numerical noise. |
| What is DSG and do you trust it? | A VLM answers a yes/no checklist made from the caption. It is noisy (test-retest SD .172) and not human-validated, so it is secondary; CLIP is the headline fidelity metric, as in BrickGPT. |
| What would you do with more time? | (1) Support-state tags in the sequence so the model knows which hanging bricks still need a tie; (2) density-aware preferences or a stability + fill reward; (3) decode-time handling of stray single bricks. |
| Where did AI help? | Coding experiment scripts, analysis and figures (Claude); VLM judges (DeepSeek, Gemini). We designed the method, chose experiments, checked every number against raw logs and the Gurobi labels, and inspected renders by eye. |

Answering tips: answer in one sentence, then give the number. If you don't know, say "we didn't measure that; here's what we'd expect". Never claim "first", "solves stability" or "improves fidelity".

### 8.5 Rubric checklist: how each item scores high

| Rubric item | What graders look for | What we put on the poster |
| --- | --- | --- |
| Motivation (task, data, metrics, related work) | Clear task, dataset, metric, why it matters, related work | Panel 1 (13.7% stable without rollback) + Panel 2 (≥8 refs, incl. BrickDPO) + Panel 4 metrics |
| Methods | Method understandable from the poster alone | Fig. 1 pipeline + 3 bullets: data from own rollbacks, prefix pairs, DPO + NLL, LoRA |
| Results (reasonable, explained, errors analyzed) | Numbers with uncertainty, comparisons to baseline, **error analysis** | Fig. 2 with CIs, table with S&ND, D3 failure breakdown, D4 density analysis, failure examples |
| AI Use & Human Work | All 5 required items, specific | A short boxed paragraph in Panel 9: tools, uses, human work, verification, lessons. **Still to write.** |
| Aesthetic & Organization | Course template, 3×1 header + 3×3, readable figures, consistent colors | Use our JPGs at full panel width; same arm colors on every figure; ≤ 40 words of text per panel |
| Clarity | Takeaway obvious within 10 seconds | Takeaway banner in the header; bold one number per panel |
| Length (2 pt) | 9 min ± small margin | Rehearse once with a timer |
| Everyone contributed (2 pt) | Each member speaks | 3 × ~3 min split above |
| Q&A | Confident, honest answers | §8.4 table; each person knows D1–D4 |

### 8.6 Other suggestions

- Put the S&ND bar next to Stable@1 on every results figure. It pre-empts the "solid blocks" question and shows we are honest.
- Use one showcase sheet (S1 or S2) as the visual centre of the poster. Label it "curated: SFT falls, DPO stands".
- Put one failure example next to it (figB). Showing failures scores on "errors analyzed".
- Keep the colour code: grey = SFT/GT, green = prefix-DPO, orange = add-on arms.
- Write numbers as percentages on the poster (14% → 44% → 62%); use decimals only in tables.
- If the PDF is due Wed, submit with dev131 numbers and a footnote: "fresh-test results presented at the session". Confirm with the TAs whether replacing the PDF later is allowed.
- For the Dec 10 executive summary, reuse D1–D8 as the Results/Analysis outline; the negative table becomes the Research Log.
