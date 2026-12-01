# BrickGPT DPO — Team Progress Update & Storyline

Updated Dec 1, 2026 (evening ET) · Ivan · Live version (editable, with comments): https://claude.ai/artifact/UtY7QAeysSfzeH2PqDyqez

## TL;DR

Prefix-DPO (DPO on BrickGPT's own rollback prefixes) is our working method: Stable@1 on dev131 goes **.137 (SFT) → .443 (ep2) → .618 (ep4)** with CLIPScore unchanged. Every add-on we tried since (6 lines of work, 9+ arms) raised stability only by making builds denser, or not at all.

- **Headline:** ~3–4.5× single-pass stability over BrickGPT SFT, rollback off, same CLIP. Report Stable@1 (tol 0 and 1e-6) + CLIPScore, as in the BrickGPT paper.
- **Main analysis finding:** stability-only preference labels are confounded with density. DPO learns "same number of bricks, ~30% bigger, legs merge" as the shortcut to stability. Balancing fill at the pair level does not remove it.
- **Caveat:** after excluding dense builds, ep4 vs ep2 is n.s. (p=.27). On a second new dev set (dev2, 130 captions) ep2 = .354, lower than on dev131.
- **Must cite** F25 10-423 "BrickDPO" (near-identical rollback→DPO on cars).

**Deadline check (please confirm):** the handout lists "Final Poster PDF Submission – due Wednesday, November 2nd, 11:59pm". That date is a typo; it most likely means **Wed Dec 2, 11:59 PM**, i.e. tomorrow and *before* our Thu 23:59 data freeze. Presentation is Fri Dec 4, 6:50–10:00 PM (9 min talk + 3 min Q&A). If the PDF is due Wed, the poster must be built from dev131 numbers, with fresh-test numbers swapped in only if a resubmission is allowed. Final executive summary (5–6 pages) is due Dec 10.

## 1. Results

**Setup.** Base = BrickGPT SFT (Llama-3.2-1B, LoRA). Harvest rollback events while sampling train captions (Gurobi stability labels), build (chosen, rejected) pairs at the rollback prefix, train DPO (beta .1, rpo_alpha 1.0). Eval = dev131 (131 held-out chair/table captions), one sample per caption, rollback off, upstream rejection sampling on. Hardware: 2× AWS g5.2xlarge (A10G 24 GB).

**Metrics.** Stable@1 = first sample stable (Gurobi tol 0 / 1e-6). S&ND = stable *and not dense*, over all 131. Dense = fill > GT fill + .1 (GT fill .320). CLIPScore on Cycles renders. DSG = caption checklist answered by a VLM (DeepSeek "both" view format; Gemini as 2nd judge).

**Main table (dev131, single seed).** Every arm after ep2 starts from ep2.

| Model | Stable@1 tol0 / 1e-6 | S&ND tol0 | CLIPScore | DSG DeepSeek / Gemini | fill / dense |
| --- | --- | --- | --- | --- | --- |
| GT | – | – | .333 | .900 / – | .320 / – |
| BrickGPT SFT (baseline) | .137 / – | – | – | .804 / – | – |
| **Prefix-DPO ep2** | **.443 / .489** | .359 | .327 | .763 / .688 | .328 / 24% |
| **Prefix-DPO ep4** | **.618 / .626** | .420 (n.s. vs ep2, p=.27) | .324 | .722 / – | .361 / 31% |
| FVB (first-violation branching) | .603 / .702 | .267 | .332 | .706 / .609 | .472 / 58% |
| FVB fill-balanced pairs | .595 / .679 | .290 | .334 | .730 / .643 | .448 / 52% |
| stab-h2 (stability-only labels) | .458 / .550 | .183 (worse, p=.0008) | – | .706 / .629 | .454 / 58% |

ep4 vs ep2 Stable@1 p=.0008; CLIP −.003 and DINO −.004, both n.s. FVB arms gain CLIP +.005/+.007 (sig) while DSG drops: CLIP does not see the densification. Epochs were picked on dev131, so ep2→ep4 is a dose curve.

**Second dev set (dev2).** 130 new captions (80 tables / 50 chairs), zero overlap with dev131, fresh test and harvest. ep2 = Stable@1 .354 / .369, S&ND .292, dense 21.5%. Lower than dev131 (.443), so dev131 numbers are optimistic. fill_s24 and ep4 on dev2 were running at 17:10 ET.

**Negative results (all on dev131).**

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
| Fidelity-DPO between stable siblings | not run | Only 17% of cuts give reliable pairs (gate 30%); DSG test-retest SD .172 |
| Shape / scan cuts for FVB | 1/6 captions, 31% yield | No usable pairs |

## 2. Analysis: why stability DPO makes builds solid

The stability gain and the density gain move together in every arm. The evidence points to a learned local shortcut, not to one bad pair set.

1. **Labels are confounded with density.** In the 190 FVB train pairs the chosen build is denser than the rejected one in 116 pairs vs 52 (sign p≈1e-6). Same brick count and height: chosen = same bricks packed tighter, rejected = holey and scattered.
2. **Balancing fill at the pair level does not fix it.** Fill-sign-balanced pairs (128) still give 52% dense builds (vs 58% unbalanced, 24% ep2).
3. **What "denser" means per brick** (fill_s24 vs ep2, dev131): brick count unchanged (~109), mean brick area 7.1 vs 5.4 (~30% bigger), 1x1 share 5% vs 11%. Tables: leg fill .23→.34, leg components 3.1→2.6 (legs merge), leg height 8.3→6.6 (legs shorten). In the pairs, the signal sits in the top zone and per brick (chosen bricks more supported, 104 vs 22), not in the legs. Hypothesis: DPO learns a zone-agnostic rule "big brick, fully supported" that spills into legs.
4. **Failure modes are mostly floating bricks, not collapse.** 67/131 ep2 builds (51%) have floating parts; 199/232 floating components are single stray bricks. Only ~4.6% are real structural collapse. ep2 places hanging bricks at the GT rate (11.3% vs 10.5%) but only ties 81% of them back in: the model seems to lose track of which bricks still need support.
5. **Metric caveats.**
   - Tolerance artifact: 21/36 idx-0 "unstable" builds are stable at tol 1e-6. Always report both tols.
   - CLIPScore hides densification (FVB arms *gain* CLIP while DSG drops). DSG vs CLIP Spearman: .41 per build, .76 per arm.
   - DSG judge is noisy (test-retest SD .172) and not yet validated against human labels.
   - Held-out pair accuracy is a weak proxy (~60% ceiling across all arms; ep4 scores .58 on FVB held-out pairs).
6. **Trade-off in training.** lr 2e-4: held-out acc .61–.69 but chosen log-prob collapses; lr 5e-5: log-prob stable but acc ≤ .60.

## 3. Sample gallery

Renders from dev131. Green label = stable at tol 0, red = unstable. "RFT" and "gtsft_prefix" are older side arms.

**Fig A. Good cases.** SFT builds fall over; ep4 builds the same object and stands. Row 4 (compact chair) is the cleanest poster example: ep4 matches GT shape at similar brick count.

![Fig A good cases](docs/img/figA_good_cases.jpg)

**Fig B. Failures and blocky ep4.** Top 2 rows: ep4 still fails (stray foot bricks, cluttered armchair). Bottom 2: ep4 over-builds (407 bricks for a 93-brick round table; a 315-brick tower for a 73-brick table). These are the "densified / runaway" cases behind the p=.27 caveat.

![Fig B failures and blocky ep4](docs/img/figB_failures_blocky.jpg)

**Fig C. Densification from FVB.** Largest fill jumps ep2→FVB. FVB turns open tables into solid blocks (fill .76–.82 vs GT .21–.36); it is "stable" but loses legs and the open underside, and DSG drops to 0 on several.

![Fig C densification](docs/img/figC_fvb_densified.jpg)

## 4. Proposed storyline (Ivan's view, for team discussion)

**One-line claim:** BrickGPT's own rollback events are free preference data; DPO on rollback prefixes lifts single-pass Stable@1 from .137 to .443 (ep2) and .618 (ep4) with CLIPScore unchanged, and the main side effect, densification, is a measurable shortcut we characterize.

- **Headline metrics:** Stable@1 (both tols) + CLIPScore, same as the BrickGPT paper. DSG as a secondary fidelity check, without a thickness penalty.
- **Ivan's framing of thickness:** proportion/thickness is a separate, next problem. On a 20×20 grid exact proportions are hard anyway; a thicker chair that stands is still the right chair.
- **Analysis as a contribution:** "stability-only labels teach a big-brick shortcut" (§2) is a real, well-supported finding, backed by 3 arms that all densify. It turns the negative results into a story.

**Caveats we must state, not hide:**

- ep4 vs ep2 is n.s. after excluding dense builds (S&ND .420 vs .359, p=.27). Safe claim: ep2 vs SFT. ep4 = dose curve; epochs picked on dev131; single seed.
- DSG shows a fidelity cost (SFT .804 → ep4 .722, p=.016). If DSG is shown, this is shown.
- dev2 gives ep2 .354 vs .443 on dev131. Final numbers come only from the fresh test (run once).

**Prior work (must cite):** F25 10-423 "BrickDPO" did rollback→DPO on cars (prefix in prompt, 3.4k pairs; regenerations 9.24→3.92 with rollback ON). Our differences: furniture (chairs, tables), rollback OFF single-pass metric, prefix vs local pair comparison, the densification analysis, DSG fidelity. Also related: Rollback-Free (2605.06947), LEGO PVPO (2606.07602), BrickWright. Overlap notes: `proposal/brickdpo_overlap.md`.

## 5. Poster outline (checked against the course handout + Poster rubric)

Format required by the handout (§2.4): 9 slides in a 3×3 grid under a 3×1 header, course template (Google Slides / PowerPoint), one group PDF on Phigrade named `{GROUP NUMBER} - {PROJECT TITLE}`, with a brief but legible human-work + AI-use disclosure. Talk = 9 min + 3 min Q&A, everyone presents.

| Panel | Content | What we have | Rubric item |
| --- | --- | --- | --- |
| Header | Title, 3 authors, group #, one-line takeaway | Title options in `poster_content.md` | Organization |
| 1. Motivation & task | BrickGPT = SFT only, stability enforced by rollback at inference. Rollback off: Stable@1 .137. Question: can rollback be distilled into the policy? Data: StableText2Brick chairs + tables. | Ready | Motivation |
| 2. Related work | BrickGPT, BrickDPO (F25), DPO, RFT/rejection sampling, Rollback-Free, LEGO PVPO, BrickWright, DSG. What is new vs BrickDPO. | Ready (cite list in `poster_content.md` §12) | Motivation (related work) |
| 3. Method figure | Sample → rollback event → prefix pair (stable vs rolled-back continuation) → DPO → eval rollback OFF | **Figure not drawn yet** | Methods |
| 4. Setup & metrics | Pair counts, dev131 / dev2 / fresh test 200, Stable@1 two tols, S&ND, CLIP, DSG, hardware, cost | Ready | Motivation (metrics), Methods |
| 5. Main result | Main table + dose curve SFT → ep2 → ep4 (Stable@1 vs dense rate) | dev131 ready; **fresh test Thu** | Results |
| 6. Examples | Fig A (good) + 2 failures from Fig B | Ready | Results, Clarity |
| 7. Analysis: big-brick shortcut | Pair confound 116 vs 52; per-brick stats; Fig C; "CLIP misses it, DSG sees it" | Ready | Results (error analysis) |
| 8. What didn't work | Compact negative-results table + failure modes (51% floating, mostly single stray bricks) | Ready | Results (why methods behave as they do) |
| 9. Limitations, future work, AI use & human work | Densification/proportion, single seed, epoch picked on dev; future: support-state tags, proportion prior, GRPO. Disclosure: tools, uses, human parts, verification. | **Disclosure text not written** | AI Use & Human Work |

**Gaps vs requirements (fix before the PDF):**

| Gap | Rubric / handout item | Fix | Owner (proposed) |
| --- | --- | --- | --- |
| PDF due date may be Wed Dec 2 (handout typo "Nov 2") | Handout §2.4 | Confirm on Piazza/Phigrade today | Megha |
| No method overview figure | Methods, Clarity | Draw one pipeline figure | Megha |
| AI-use + human-work disclosure not drafted | AI Use & Human Work (5 required items) | Draft from `AI_USE_LOG.md`: tools (Claude, DeepSeek, Gemini), uses, human parts, how verified (Gurobi labels, re-runs, red-team review, eyeballing renders) | Ivan |
| DSG judge not human-validated | Results ("are results reasonable") | Blind-label 60 pairs, or present DSG as unvalidated | Elwin + Ivan |
| Single seed, epochs picked on dev | Results | Fresh test once; seed 2 if Ivan approves; label ep4 as dose curve | Ivan |
| SFT CLIPScore missing | Results | Compute from existing renders | Elwin |
| Replication of BrickGPT baseline vs paper | Handout §1 (replication required) | One line: our SFT Stable@1 vs paper's number, same sampler | Megha |
| Group number | Phigrade file name | Look up | anyone |
| Everyone presents, 9 min | Presentation length / all contributed / Q&A | Split talk 3 ways, one rehearsal Fri | all |

The final executive summary (Dec 10, 5–6 pages + appendices) also needs: Code Overview with line numbers, a timeline/hours table, a Research Log (this doc's negative results are most of it), and compute (GPU-hours, ~$160 so far, plus a plan for an extra $450 / $1,000).

## 6. Next steps to the freeze (Thu Dec 3, 23:59 ET)

Default submission: prefix-DPO (ep2 main, ep4 as dose curve, with dense-corrected numbers). Experiments still running are for one more shot at "stable without densifying".

| When (ET) | Item | Owner | Status |
| --- | --- | --- | --- |
| Tue ~6–7 PM | RFT-nd v3_hi on dev131 (SFT on ep2's own stable *and* non-dense builds, no DPO term; pre-mortem risk = template collapse) | Ivan (boxes) | running |
| Tue ~6–7:30 PM | dev2: fill_s24 and ep4 | Ivan (boxes) | running |
| Tue night → Wed 08:00 | Overnight harvest with BrickGPT SFT + original rollback pipeline on new captions (leak-filtered) | Ivan (boxes) | planned |
| Wed 12:00 → 18:00 | **prefix_big**: same recipe as ep2 but from SFT on the bigger pair set, 36 / 72 steps. Pre-registered read: if 72 steps reach ep4 Stable@1 with lower density, densification came from the small 284-pair set; if equally solid, it comes from the stability signal itself | Ivan | planned |
| Wed | Poster PDF (if due Wed 23:59): build from dev131 numbers | all | **to confirm** |
| Wed | Method figure, AI-use disclosure, SFT CLIP, baseline replication line | see §5 gap table | to do |
| Wed 23:00 | Lock fresh-test model list: SFT, ep2, ep4 (+ prefix_big if it passes the density guard, + seed 2) | team | decision |
| Thu afternoon | Fresh test, run once (200 captions: 122 tables / 78 chairs) | Elwin (eval), Ivan (GPU) | scheduled |
| Thu evening | Seed 2 (only if Ivan approves) | Ivan | open |
| Fri 6:50 PM | Poster session; Ivan prints | all | |

**Decisions for the team:**

- [ ] Headline metrics: Stable@1 (both tols) + CLIPScore; DSG secondary, shown with its fidelity cost.
- [ ] Lead with "big-brick shortcut" analysis as a second contribution (recommended).
- [ ] FVB in the fresh test as a reported "guard-failed" model, or negative-results table only.
- [ ] Seed 2 Thu evening.

Full logs, scripts and per-sample files: `notes/STATE.md`, `dsg/results/dev131_combined_table.md`, `notes/fvb_full/`, `notes/leg_fix/SPEC_leg_fix.md`, `notes/decoding_side/SHORTLIST.md`, `notes/objective_ideas/`.

_AI-generated draft (Claude), compiled from the team's experiment logs; numbers checked against the source files listed above._
