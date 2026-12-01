# BrickGPT DPO — Team Progress Update & Storyline

Dec 1, 2026 · @Ivan

## TL;DR

Prefix-DPO (rollback prefixes → DPO) is our working method: Stable@1 on dev131 goes **.137 (SFT) → .443 (ep2) → .618 (ep4)**, with CLIPScore basically unchanged. Everything we tried on top of it this week was a negative result.

- **Headline story:** prefix-DPO raises physical stability \~4.5x over BrickGPT SFT without hurting CLIP. Report Stable@1 + CLIPScore (same metrics as the BrickGPT paper).
- **Known side effect:** DPO builds get thicker/denser (fill .33 → .36 for ep4). We frame proportion/thickness as a separate problem and future work, not a failure of the method.
- **Caveat the team must know:** once densified builds are excluded, ep4 vs ep2 is not significant (p=.27). ep2 vs SFT is the solid claim; ep4 is a dose curve.
- **Must cite** F25 10-423 "BrickDPO" (near-identical rollback→DPO on cars). Drop any "first to do this" wording.
- **Freeze:** Thu Dec 3, 23:59 ET. Poster session Fri Dec 4 night. Fresh test set runs once, Thu afternoon.

## 1. Current progress

**Setup.** Base = BrickGPT SFT. We harvest rollback events during sampling (Gurobi stability labels), build (chosen, rejected) pairs at the rollback prefix, and train DPO. Eval set = dev131 (131 held-out captions, chairs + tables). Stable@1 = first sample is stable, reported at Gurobi tol 0 and 1e-6 (the 1e-6 number fixes a tolerance artifact: 21/36 "unstable" builds were stable at 1e-6).

**Main results (dev131, single seed).** DSG = caption-fidelity checklist judged by a VLM (DeepSeek); fill = voxel fill ratio (GT .320); dense = fill > GT + .1.

| Model | Stable@1 tol0 / 1e-6 | CLIPScore | DSG (DeepSeek) | fill / dense rate |
| --- | --- | --- | --- | --- |
| GT | n/a | .333 | .904 | .320 |
| BrickGPT SFT | .137 |  | .849 |  |
| Prefix-DPO ep2 | .443 / .489 | .327 | .782 | .328 / 24% |
| Prefix-DPO ep4 | .618 / .626 | .324 | .754 | .361 / 31% |
| FVB (it1 e2) | .603 / .702 |  | .706 | .472 / 58% |

ep4 vs ep2: p=.0008 (Stable@1); CLIP −.003 and DINO −.004, both n.s. On the 24 ep4 builds >1.5× GT size, CLIP drops .015 (sig). Epochs were picked on dev131, so ep2→ep4 is a dose curve, not a tuned result.

**What else we tried (all negative or no gain):**

| Idea | Result | Takeaway |
| --- | --- | --- |
| Local-pair DPO (local\_m5) | .389 | Prefix pairs beat local pairs |
| Guard-SFT (teach self-repair) | targets \~90% wrong; fixed version sft\_support .214 (n.s. vs SFT) | Synthetic repair targets get memorized |
| On-policy DPO (118 pairs) | no gain | Too few pairs / steps |
| Best-of-N re-rank DPO (bonA) | .420, DSG .837 | Teaches "shorter", not "stabler" |
| BoN noE / noE×2 | .443 / .237 | Worse when scaled |
| LLM repair of unstable builds | stopped | Copies GT or goes off-caption |
| Arm A (delete floating bricks) | DSG .673 | Hurts fidelity |
| Shape-filtered prefix pairs (ep8) | .496, worse IoU | Shape filter did not help |
| FVB: first-violation branching DPO | .603 in 24 steps, but 58% dense, DSG ↓ (Gemini .688→.609, sig) | Stability labels are confounded with density (chosen denser in 116 of 190 pairs, rejected denser in 52) |

**Running now (results \~2:15–3:45 PM ET today):** stab-h2 (stability-only labels, matched 190 pairs) and FVB-fill (pairs balanced on fill sign, 128 train pairs) on dev131.

## 2. Proposed storyline (Ivan's view, for team discussion)

**One-line claim:** Rollback prefixes from BrickGPT's own sampler are free preference data; DPO on them raises Stable@1 from .137 to .443–.618 while CLIPScore stays within .006–.009 of GT (ep4 vs ep2 n.s.).

**Poster flow:**

1. **Problem.** BrickGPT is SFT-only and relies on rollback at inference time. Its first-shot builds are mostly unstable (Stable@1 .137).
2. **Method.** Turn rollback events into prefix-level DPO pairs (stable continuation vs the one that triggered rollback). No new labels, no RL.
3. **Headline result.** Stable@1 .137 → .443 (ep2) → .618 (ep4), reported at tol 0 and 1e-6. CLIPScore .327 / .324 vs GT .333, ep4−ep2 n.s.
4. **Fidelity.** Show DSG as a secondary check, without a thickness penalty. Ivan's argument: proportion and thickness are a separate problem; on a 20×20 grid exact proportions are hard anyway, so a thicker but stable chair is still the right chair.
5. **What didn't work.** A compact table of the negative results above. This is a real finding: stability labels alone push the model toward denser builds (FVB pair audit), and BoN pairs teach "shorter", not "stabler".
6. **Limitation + future work.** Densification / proportion (ep4 dense rate 31% vs ep2 24%); a proportion-aware or category-prior reward is the next step.

**Caveats we must state, not hide:**

- ep4's gain over ep2 is not significant once dense builds are excluded (stable-and-not-dense .420 vs .359, p=.27). Safe claim: ep2 vs SFT. ep4 = dose curve, epochs picked on dev131, single seed.
- DSG with DeepSeek shows a fidelity cost for ep4 (SFT .849 vs ep4 .754; earlier run sft−ep4 +.082, p=.016). If we report DSG at all, we report this. The DSG judge is not yet validated against human labels.
- Final numbers come only from the fresh test set (run once Thu), not dev131.

**Prior work (must cite):** F25 10-423 project "BrickDPO" did a near-identical rollback→DPO on cars (3.4k pairs). Our differences: furniture categories (chairs, tables), prefix vs local pair comparison, the negative-result table, density analysis, and DSG fidelity. Also related: Rollback-Free (2605.06947), LEGO PVPO (2606.07602). Overlap notes: `proposal/brickdpo_overlap.md` on Ivan's Mac.

## 3. Next steps to the freeze (Thu Dec 3, 23:59 ET)

Default plan: submit prefix-DPO (ep2 main, ep4 as dose curve). The open items below are what we can still add.

| When (ET) | Item | Owner (proposed) | Status |
| --- | --- | --- | --- |
| Today 2:15–3:45 PM | stab-h2 and FVB-fill dev131 results; keep only if they pass the densification guard | Ivan | running |
| Today–Wed | SFT CLIPScore on dev131 (missing cell in the main table) + CLIP/DINO per category | Elwin | to do |
| Today–Wed | Blind-label 60 DSG pairs to validate the judge (label page exists) | Elwin + Ivan | to do |
| Wed | Replication sanity: BrickGPT baseline Stable@1 vs paper Table 1, same sampler settings | Megha | check |
| Wed | Poster draft: method figure, main table, negative-results table, example renders (good + dense) | Megha + Ivan | to do |
| Wed 11 PM | Lock the model list for the fresh test: SFT, ep2, ep4 (+ seed 2, + FVB as "guard-failed" if we decide) | team | decision |
| Thu afternoon | Fresh test set, run once (200 captions: 122 tables / 78 chairs): Stable@1 both tols, CLIP, DSG | Elwin (eval), Ivan (GPU) | scheduled |
| Thu evening | Seed 2 of prefix-DPO (only if Ivan approves) | Ivan | open |
| Thu 23:59 | Data + training freeze |  |  |
| Fri | Final poster content; Ivan prints | all |  |

**Decisions for the team:**

- [ ] Agree on the headline metrics: Stable@1 (both tols) + CLIPScore, DSG secondary without a thickness penalty.
- [ ] Include FVB in the fresh test as a reported "guard-failed" model, or leave it in the negative-results table only.
- [ ] Run seed 2 Thu evening (makes the ep2 vs SFT claim stronger; costs GPU time on the last day).
- [ ] How much of the negative results goes on the poster (suggest: one compact table).
