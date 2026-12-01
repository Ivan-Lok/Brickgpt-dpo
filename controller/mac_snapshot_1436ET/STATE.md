# STATE (handoff file). Keep the part above the action log under 40 lines. Previous version: notes/STATE_archive_20261130_1355ET.md
Updated 2026-11-30 13:55 ET by the driving (Controller) thread. Jobs, tmux names, scripts, budget: QUEUE.md. 4-day plan: PLAN_4DAY.md (draft).

## Deadlines, budget, roles
- Freeze data+training Thu 12/3 23:59 ET; no job starts after ~Thu 6 PM ET (run_if_time.sh v3). Poster session Fri 12/4 night; Fri day = poster content.
- Budget: ≈ $88 spent of the $250 hard cap at 13:55 (credit $270). Through Thu: queued jobs only ≈ $106; both boxes nonstop ≈ $290 (over). Warn past $230.
- Controller drives East/West over SSH from the Mac and owns QUEUE.md. Both boxes have IAM role brickgpt-ec2-ssm; SSM agents Online (13:39). Nightwatch runs until Thu (its command-channel freeze is still 11-30 11 PM ET).
- Ivan's decisions today: seeds after the poster; GT NLL is reported, not a gate; judge shape/fidelity by CLIP/DINO, not GT match; freeze Thu 23:59.

## Results, 131 prompts, Stable@1 tol 0 (runs/final, runs/guard_harvest/eval)
- SFT .137 | local_m5 .389 | prefix ep2 .443 | ep3 .496 | ep4 .618 (p=.0008 vs ep2, GT NLL +16.6%) | ep5 eval paused 36/131 (+32.8% NLL; those 36: .611 vs ep4 .528, p=.61).
- sftsup_prefix_ep4 .542 (71/131; tol 1e-6 .649 vs ep4 .626; vs ep4 +24/−34 p=.24; NLL +12.3%) -> its shape run HELD. East re-classifies West's ep4 identically (81/131, 0 differ).
- arm A (sft_support->prefix ep2) .458, IoU worse; sft_support alone .190 on 42 (131 eval running); on-policy DPO (118 pairs) no gain.
- CLIP/DINO on 131 (runs/clip_eval/per_build.jsonl): CLIPScore GT .333, SFT .322, ep2 .327, ep4 .324; ep4−ep2 ns; SFT−GT −.011 [−.016,−.007]; on ep4's 24 long (>1.5×GT) builds ep4 < ep2 (DINO −.028).
- Caveats: epochs picked on the eval set, single seed -> report ep2-5 as a dose curve; ep2 is the pre-registered comparison. Shape (42): IoU SFT .156, ep2 .187, ep4 .217; ep4 denser.
- Cause: pairs encode stability only; of 284 prefix pairs, 63 have a denser chosen and 102 have chosen IoU <= rejected. Nothing teaches caption fidelity.

## Running / queued (13:55 ET, estimates)
- West: shape_prefix_ep8 (~14:25) -> gtsft_prefix_ep4 (~16:05) -> sftsup_mix_prefix_ep3 -> sftsup->prefix ep2 eval -> ep4+guard -> ep5 eval resume (~22:10).
- East: sft_support 131 (~14:15) -> gtsft_sftsup_prefix_ep4 (~15:55) -> gate (HOLD); CLIP dispatcher renders the rest (~17:00); then sync and stop East.

## Pending decisions
- DECIDED 13:51 ET (Ivan: "不如做埋先？等我考完返黎再傾睇下點", read as): cancel nothing; add RFT control + transfer on East after
  gtsft_sftsup; no CLIP-filtered DPO now (SFT on-prompt .740 = ep4 .740); sftsup_shape stays HELD; the rest after his quiz.
  Files on the boxes, sha-checked 13:58 ET: sft_support/arm_v5.sh (b53bdab2, both), sft_support/transfer_eval_v2.sh (1dc032a3, both),
  East: runs/final/data/eval_other.json (184b023c), runs/guard_harvest/train/prefix_ep4/ (adapter 4dfbf7c1). Commands: QUEUE.md "Ready to launch".
- Mac-free handover: S3 copy of project/ (waiting for Ivan's own OK). nightwatch freeze extension to Thu 23:00 (waiting for Ivan's own OK).

## New files (sha-checked)
- runs/guard_harvest: mix_shape_prefix (137 pairs, 6aa65a3e...08477), mix_shape_offon_prefix (185, abdd6cd9...67a7, not launched), mix_gt_sft (256 GT builds, ab186d9e...7fb83).
- sft_support/arm_v3.sh (32f27e20, kind gtsft; on the boxes it is arm_v4.sh); clip_eval/ + runs/clip_eval/ (results_*, per_build.jsonl); spend.py.

## Open questions for Ivan
- Main line: DPO (recommended) vs sft_support. PLAN_4DAY.md is a DRAFT Ivan has not reviewed (decision after the ~2 PM results): launch nothing from it before Ivan's OK.
- Primary metric proposal: "stable AND on-prompt" (CLIP caption score >= GT's 10th percentile).

## Action log (appended by nightwatch/pull_log.py)
- 2026-11-30T04:01:14Z west nightwatch baseline ok | 6 old markers and 45 status lines ignored
- 2026-11-30T04:01:14Z west nightwatch test_alert ok | sent a test notification
- 2026-11-30T04:01:15Z east nightwatch baseline ok | 5 old markers and 42 status lines ignored
- 2026-11-30T04:01:15Z east nightwatch test_alert ok | sent a test notification
- 2026-11-30T04:55:01Z east builder-thread command ok | 20261130-0454-e-ping ping: pong (reason: test the command channel after setup)
- 2026-11-30T04:55:03Z west builder-thread command ok | 20261130-0454-w-ping ping: pong (reason: test the command channel after setup)
- 2026-11-30T05:21:15Z west builder-thread clear_false_alert ok | sftsup_then_dpo: the first local-only run was stopped on purpose (repo STATE.md); not a crash
- 2026-11-30T06:16:46Z east builder-thread clear_false_alert ok | dpo_support: a status note that only mentions the kept FAILED marker was read as a new failure
- 2026-11-30T06:20:18Z west builder-thread command ok | 20261130-0620-w-killtest stop_job: stopped tmux nw-killtest: 8 processes ended, none left; job: no job (reason: test the remote kill path on a dummy session (Ivan asked at 06:08Z))
- 2026-11-30T09:50:02Z east nightwatch idle_stop ok | idle 60 min; OS shutdown (EC2 stop) in 2 min
- 2026-11-30T12:45:02Z west nightwatch idle_stop ok | idle 64 min; OS shutdown (EC2 stop) in 2 min
