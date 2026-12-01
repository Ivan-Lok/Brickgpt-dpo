# 4-day plan, Mon 11/30 -> Thu 12/3 23:59 ET freeze (AI-generated; planner thread; v2 2026-11-30 13:30 ET)

**STATUS: DRAFT, NOT APPROVED.** Ivan decides after today's ~2 PM results. Nothing below launches without his OK.
v1 (review thread, 13:00 ET): notes/PLAN_4DAY_v1_20261130_1300ET.md. Readout tables: runs/clip_eval/onprompt_*.md.

## What changed since v1
- CLIP batch 1 (131): mean CLIP GT .333 / ep2 .327 / ep4 .324; DINO ep2 .887 / ep4 .883; ep4 - ep2 n.s.
- Stable AND on-prompt (S∧O; on-prompt = CLIP >= GT p10 = .307): ep2 .405 -> ep4 .489 (+27/-16, p=.13).
  On-prompt alone: ep2 .817 -> ep4 .740 (+11/-21, p=.11). Ranking holds at GT p5 and p25.
- Off-prompt builds are mostly long ones: builds > 1.5x GT are on-prompt only 42-45% (ep2 n=11, ep4 n=24),
  vs 81-85% for the rest. ep4's extra misses come mostly from having more long builds.
- So DPO's fidelity cost looks small. The poster's "controlled study" gaps (RFT control, transfer, rollback-ON,
  dev-set epoch) now add more than new fidelity recipes. Fidelity work stays conditional on SFT's CLIP (~2 PM).
- Seeds removed (Ivan: after the poster). Budget below keeps a post-poster seed reserve.

## Decision points today (results -> what changes)
| ~ET | Result | If | Then |
|---|---|---|---|
| 1:23 DONE | sftsup_prefix_ep4 Stable@1 (gate 78/131) | **71/131 = .542, gate failed** (vs ep4 81/131: +24/-34, p=.24; IoU .197 vs .221). At tol 1e-6: 85 vs 82 (+29/-26, p=.79). Classifier identical across boxes (Controller, 13:44 ET); the gap is real (14 builds with score in (0, 1e-6]) -> report both tols for this arm | sftsup_shape HOLDs. Proposed: main line = BrickGPT-init DPO, sftsup -> negatives panel; drop gtsft_sftsup_prefix_ep4 (East) + sftsup_mix_prefix_ep3 (West), -$4.5; keep sftsup->prefix ep2 131 (init ablation at ep2 + ep4). Asked Ivan 13:27 ET |
| 1:49 DONE | SFT CLIP vs ep4, same captions | **SFT on-prompt .740 = ep4 .740 (+20/-20, p=1); S∧O SFT .084 -> ep2 .405 -> ep4 .489 (ep4 vs SFT +58/-5, p=2e-12)** | Branch A: claim "DPO raises S∧O 8% -> 49% with base-level fidelity"; fidelity recipes optional; no CLIP-filtered DPO on East's free slot (recommended; told Controller, Ivan to confirm) |
| 2:31 DONE | shape_prefix_ep8 Stable@1 (GT NLL +27.5%) | **65/131 = .496 vs ep4 81/131 (+22/-38, p=.052); tol 1e-6 70 vs 82 (p=.13); IoU .172 (ep4 .221, SFT .173); >1.5x GT builds 31 (ep4 24)** | shape filter backfired -> negatives panel. Also sft_support 131: 28/131 = .214 (vs SFT +24/-14, p=.14) |
| 3:40 / 4:45 | GT SFT on ep4 / on sftsup_prefix_ep4 | S∧O up, Stable@1 kept | "GT anchoring" fix; else negatives panel |

## Tue-Thu proposal
**Core, both branches (~US$17, independent, each one job):**
1. RFT control: chosen-only NLL on the same 284 prefix pairs from SFT (train_sft_repair.py: prompt = caption + prefix,
   target = chosen; arm kind gtsft with A_REF = SFT), trainer default lr 5e-5 x 2 epochs. Answers "preference
   contrast, or just imitating stable builds?". 131 eval + render. ~$2.5.
2. Cross-category transfer: SFT / ep2 / ep4 (+ local_m5) on the 119 other-category prompts
   (sft_support/transfer_eval.sh, add ep4). ~$4.5.
3. Rollback-ON eval (upstream BrickGPT inference): SFT vs ep4, 131 prompts. Stable@1, regenerations/build, s/build.
   Practical claim: "DPO needs X fewer rollbacks". ~$8 (SFT is slow with rollback); a random 66-prompt half ~$4.
4. Dev-set epoch check: ep2-ep5 on ~50 unused train captions (disjoint from harvest 397, GT-SFT 256, eval 131);
   pick the epoch on dev, report its 131 number. Removes the "epoch picked on the test set" caveat. ~$2.5.
- Option: run 1 and 2 tonight in the slots freed by the cancelled sftsup jobs (asked Ivan 13:27 / 13:50 ET).
- Ready to hand to Controller after Ivan's OK (files on the Mac, not installed on any box):
  - RFT: `A_REF=AvaLovelace/BrickGPT SFT_LR=5e-5 SFT_EP=2 K=3 bash sft_support/arm_v5.sh rft_prefix_ep2 gtsft runs/guard_harvest/mix_prefix_only`
    (arm_v5.sh sha b53bdab2... = arm_v3.sh + `--epochs ${SFT_EP:-1}` for gtsft; 36 steps = DPO ep2's step count).
  - Transfer: `bash sft_support/transfer_eval_v2.sh` (sha 1dc032a3...; sft / ep2 / ep4 on the 119 other-category prompts;
    needs runs/final/data/eval_other.json and, on East, the prefix_ep4 adapter copied in). ~3 h, ~$3.7.

**Branch B only (fidelity is core), ~$10:** render + CLIP the 284 pair builds (prefix+chosen, prefix+rejected); keep
pairs with chosen CLIP >= rejected CLIP and chosen <= 1.5x GT bricks; DPO, ep4-matched steps; 131 eval + render.
Optional: SPIN-style GT-vs-own pairs (chosen = GT, rejected = own low-CLIP harvest build, no re-harvest).

**Wed:** follow-ups of Tue (e.g. RFT at 4 epochs if RFT ~ DPO; best fidelity recipe at ep2 vs ep4); renders for every
poster model. Optional CLIP-RFT.
**Thu:** gaps only. Last GPU job starts by 6 PM; final sync, renders, figures; boxes stopped by midnight. Fri: poster.

## Budget (estimate; project/spend.py method)
- Spent ~$86 (12:53 ET). Today's approved queue -> ~$106 tonight.
- Tue ~$28, Wed ~$19, Thu ~$11 (core + branch B + follow-ups + ~1.5 h boot/sync/idle per box-day) -> ~$164 Thu night.
- Post-poster seed reserve (ep4 s1/s2, ep2 s1, best recipe x2) ~$20 -> ~$184. Headroom: ~$45 to the $230 alert,
  ~$65 to the $250 cap. Both boxes nonstop to Thu would be ~$290, so idle stop stays on.

## Open decisions (Ivan)
1. Main line: BrickGPT-init DPO (recommended) vs sft_support chain. Evidence in (n.s. either way); Ivan to confirm after his quiz.
2. Fidelity: optional (SFT CLIP = ep4). No CLIP-filtered DPO for now (13:51 ET).
3. Core: 1 (RFT) + 2 (transfer) APPROVED 13:51 ET, queued on East tonight after gtsft_sftsup (QUEUE.md item 3).
   Still open for Tue: 3 (rollback-ON eval) and 4 (dev-set epoch check).
4. Ambiguity to check with Ivan: his "做埋" may also have meant running the held sftsup_shape and/or CLIP-filtered DPO.
