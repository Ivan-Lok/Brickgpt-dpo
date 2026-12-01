# Handoff from review thread, 2026-11-30 ~13:00 ET (AI-generated)

## Deadlines and budget
- Freeze data+training Thu 12/3 23:59 ET; last GPU job starts ~Thu 6 PM. Poster session Fri 12/4 night (Ivan prints).
- AWS credit $270 total; ~$86 spent by Mon noon (billing lags ~1 day). Hard cap $250 → ~$164 / ~135 box-h left.
- Controller thread drives East/West and owns Mac project/QUEUE.md (now with spent/cap line). Nightwatch extended to Thu.

## Key results (131 prompts, Stable@1)
- SFT .137; local_m5 .389; prefix ep2 .443; ep3 .496; ep4 .618 (p=.0008 vs ep2; GT NLL +16.6%); ep5 eval paused 36/131 (GT NLL +32.8%), resumes tonight.
- arm A (sft_support→local) .458; sft_support alone 42-prompt .190 (IoU .152 ≈ SFT .156, shorter builds). On-policy DPO (118 pairs) no gain.
- 42-prompt shape check: IoU SFT .156, sftsup .152, ep2 .187, ep4 .217; fill GT .315, ep4 .374 (denser).
- Ivan's visual check: many stable ep4 builds lose the caption (e.g. solid block for "two corrugated sections").
- Selection caveats: epochs picked on eval set, single seed → report ep2–5 as dose curve; ep2 = pre-registered comparison.

## Diagnosis
- DPO pairs only encode stability. In 284 prefix pairs, 63 chosen are denser than rejected and 102 have chosen IoU ≤ rejected → DPO partly learns "denser = better". Nothing teaches caption fidelity.

## Running / queued today (Ivan approved 12:22 ET)
- West: shape_prefix_ep8 (~2 PM) → gtsft_prefix_ep4 (~3:45) → sftsup_mix_prefix_ep3 → sftsup→prefix ep2 131 eval → E*+guard → ep5 eval resume.
- East: sftsup_prefix_ep4 (~1:45) + CLIP batch 1 GT/ep2/ep4 (~1:15) → sft_support 131 eval (~2:35) → gtsft_sftsup_prefix_ep4 (~4:20) → sftsup_shape_prefix_ep8 only if sftsup_prefix_ep4 ≥78/131 → renders of the other models (~7:45 PM).
- Seeds removed for now (Ivan); plan puts them Wed.

## Files (Mac project/, all sha-checked)
- runs/guard_harvest/mix_shape_prefix (137 pairs, iou_w≥iou_l & fill_w≤fill_l+0.05; sha 6aa65a3e…08477)
- runs/guard_harvest/mix_shape_offon_prefix (185 = 137 off + 48 on-policy; sha abdd6cd9…67a7) — not launched
- runs/guard_harvest/mix_gt_sft (256 train GT builds, no eval/heldout overlap; sha ab186d9e…7fb83)
- sft_support/arm_v3.sh (arm_v2 + kind gtsft with A_REF; sha 32f27e20…fbdc)
- Examples/images: /mnt/project-files/brickgpt-project/examples/

## Proposed 4-day plan: DRAFT, Ivan has NOT reviewed it; he decides after the ~2 PM ET results (Mac project/PLAN_4DAY.md)
1. Mon: measure "stable AND on-prompt" (on-prompt = CLIP(caption,render) ≥ GT's 10th percentile); per-build scores requested from Controller. Tonight render 397 harvest final builds + pair builds.
2. Tue: GT-vs-own (SPIN-style, Chen et al. 2024) pairs: chosen = GT, rejected = model's own low-CLIP build for the same train caption (no re-harvest), mixed with shape-filtered prefix pairs; plus CLIP-filtered prefix pairs. Train + eval + render. Pick best recipe Tue night.
3. Wed: seeds (best recipe + ep2, 2 each); dev-set (~50 unused train captions) epoch check; optional CLIP-RFT SFT.
4. Thu: gaps, final renders/figures; last job 6 PM; freeze 23:59. Fri: poster.
- Budget estimate: Mon +$20, Tue $45, Wed $45, Thu $35 ≈ $145.

## Open decisions for Ivan
- Main line: DPO (recommended) vs sft_support; whether sftsup chain runs unconditionally on East.
- CLIP-filtered DPO and the SPIN-style pairs.

## Addendum 18:10Z: first CLIP/DINO batch (from the Controller; per-build: Mac project/runs/clip_eval/per_build.jsonl)
- CLIPScore GT .3332, ep2 .3270, ep4 .3244; DINO vs GT ep2 .887, ep4 .883.
- Paired ep4−ep2: CLIP −.003 [−.007,+.002], DINO −.004 [−.009,+.001]. Neither is significant.
- Captions where ep4 builds are >1.5×GT (n=24 vs 11 for ep2): CLIP −.015, DINO −.028, both significant. These subsets are chosen by output length, so treat them as descriptive only.
- Read: on average ep4 keeps prompt fidelity; the loss sits in long or blocky builds. Next step: compute "stable AND on-prompt" from per_build.jsonl. This weakens the urgency of a large fidelity fix; weigh it in the ~2 PM decision.
