# Job queue and cost (maintained by the driving thread, AI-generated)

**Spent / cap: ≈ US$88 / US$250** (13:55 ET; total credit US$270; the billing console shows US$50.95 but lags).
**Projected through Thu:** queued jobs only ≈ US$106; with Tue–Thu at today's pace ≈ US$189; both boxes nonstop to Thu 23:59 ET ≈ US$290 (over the cap). Alert line: US$230. (Estimate from `project/spend.py`: boot-journal hours at US$1.217/h incl. public IP, plus 100 GiB EBS per box.)

Updated: 2026-11-30 13:55 ET: handoff refresh (pending decisions, tmux names, scripts). Earlier 13:30: sftsup_prefix_ep4 54.2% → the shape run is HELD. Earlier 13:12: CLIP GT/ep2/ep4 done and synced; SFT moved up the render order. Earlier 12:26: all seed runs removed (until after the poster); GT SFT (gtsft) added on both boxes; new CLIP render order. All times ET (America/New_York, UTC-5). ETAs and costs are estimates.
Rate used: g5.2xlarge on demand ≈ US$1.21 per box-hour (excludes disk and data transfer).
Deadline (changed 12:39 ET): data and training freeze **Thu 12-03 11:59 PM ET** (poster session Fri night); the last GPU job starts by **~Thu 6 PM ET** (sft_support/run_if_time.sh v3 on both boxes enforces this for queued jobs). Today's plan below is unchanged. Boxes auto-stop when their queue is empty (nightwatch: 60 min idle; 30 min after 23:00 ET tonight; after that time its command channel also refuses new launches).
E* = prefix_ep4 (ep5's eval is paused, and ep5 is not compared until it finishes).
gtsft = 1 epoch of GT SFT (256 GT builds, lr 2e-5, effective batch 16, no R2 gate; GT NLL vs its own start model) on top of the best DPO model of each init. Script: the review thread's arm_v3.sh, installed as sft_support/arm_v4.sh (sha 32f27e20) on both boxes; our seed script arm_v3.sh is unchanged.

## West (us-west-2): running since 08:10 ET
Box-hours today so far: 5.7 h (US$6.9). Projected to its idle auto-stop (~23:00): 14.9 h (US$18.1).

| Job (in this order) | Status | Start | End / ETA | Cost US$ |
|---|---|---|---|---|
| Morning sync, queue setup, on-policy pairs + 2 arms (first 42) | done | 08:10 | 09:16 | 1.33 |
| prefix_ep4: train + 131 eval | done | 09:16 | 11:03 | 2.17 |
| prefix_ep5: train (GT NLL +32.8%) + eval 36/131 | paused on purpose (gens kept); peek on the 36: 61.1% vs ep4 52.8% on the same prompts (34 in the biased first 42), +9/−6, p=.61 | 11:03 | 12:06 | 1.27 |
| shape_prefix_ep8 (137 shape-filtered prefix pairs, DPO on BrickGPT), 131 | eval 105/131 at 13:50 (R2 pass; GT NLL +27.5% vs SFT) | 12:06 | ~14:25 | 2.8 |
| gtsft_prefix_ep4 (GT SFT on prefix_ep4), 131 | queued | ~14:25 | ~16:05 | 2.0 |
| sftsup_mix_prefix_ep3, 131 | queued | ~16:05 | ~18:00 | 2.3 |
| sftsup_then_dpo_prefix (ep2): 131 eval, resumes 42 | queued | ~18:00 | ~19:00 | 1.2 |
| prefix_ep4 + guard, 131 (least certain ETA) | queued | ~19:00 | ~21:00 | 2.4 |
| prefix_ep5: eval resume (95 prompts left) | queued, last | ~21:00 | ~22:10 | 1.4 |
| Idle, then auto-stop | planned | ~22:10 | ~23:00 | 1.0 |

## East (us-east-1): running since 11:30 ET (started by Ivan), IP x.x.x.x
Box-hours today so far: 2.0 h (US$2.4). Projected to auto-stop (~18:15, if the held slot stays empty): 6.8 h (US$8.3).

| Job (in this order) | Status | Start | End / ETA | Cost US$ |
|---|---|---|---|---|
| 1. sftsup_prefix_ep4: train + 131 eval | **done: 71/131 = 54.2%** [45.7, 62.5] (tol 1e-6: 64.9%); R2 pass; GT NLL +12.3%; vs prefix_ep4 +24/−34 p=.24; long 13.0%, bricks/GT 1.13, IoU .197 | 11:31 | 13:23 | 2.3 |
| 2. sft_support: 131 eval only (resumes West's 42 gens; not retrained) | eval 103/131 at 13:50 | 13:24 | ~14:15 | 1.0 |
| 3. gtsft_sftsup_prefix_ep4 (GT SFT on sftsup_prefix_ep4), 131 | queued | ~14:15 | ~15:55 | 2.0 |
| 4. sftsup_shape_prefix_ep8, 131 (gate: needed ≥ 78/131) | **HELD (71/131)**: not run; waiting for a decision on the slot (the gate itself runs after #3) | – | – | 0 |
| Sync; no manual stop (18:49Z brief): idle auto-stop after 60 min unless HOLD is confirmed | planned (after the renders; later if the slot is used) | – | stop ~18:15 | 2.1 |

CLIP/DINO renders (East; 64 samples + OIDN for every model; share the GPU only while an eval runs, memory guard; or on an idle box):
| Order | Status | ETA |
|---|---|---|
| GT + prefix(ep2) + prefix_ep4 (393), then metrics | done 13:08 (0 failed, none excluded); synced: runs/clip_eval/results_gt_ep2_ep4 + per_build.jsonl. ep4 − ep2: CLIP −0.003 [−0.007, +0.002], DINO −0.004 [−0.009, +0.001]; on ep4's >1.5× GT captions CLIP −0.015, DINO −0.028 | done |
| SFT (moved up, 13:06 brief) | done 13:48; synced: results_sft. CLIP SFT − GT −0.011 [−0.016, −0.007]; SFT − ep4 CLIP −0.002, DINO −0.005 (both CIs include 0) | done |
| shape_prefix_ep8 → gtsft_prefix_ep4 → sftsup_prefix_ep4 → gtsft_sftsup_prefix_ep4 → sft_support → arm A | dispatcher: each as soon as its 131 gens exist (sftsup_prefix_ep4 next); West outputs are copied via the Mac when they land | all by ~17:00 |

## Pending decisions (13:55 ET; nothing below is launched or cancelled without a decision)
1. **CLIP-filtered DPO on BrickGPT init** for East's held slot: decide by **3:45 PM ET** (East's gtsft ends ~15:55; after that the gate holds and East only renders, then idles).
2. **Cancel the sftsup jobs?** sftsup_shape_prefix_ep8 is already on HOLD (gate: 71/131 < 78). Still queued: East gtsft_sftsup_prefix_ep4; West sftsup_mix_prefix_ep3 and the sftsup_then_dpo_prefix (ep2) 131 eval.
3. **RFT / transfer tonight**: not queued.
   **DECIDED 13:51 ET** (Ivan's own message, read by the planner thread as): items 1–2 cancel nothing (all sftsup jobs stay; sftsup_shape stays HELD); no CLIP-filtered DPO now; RFT + transfer go on East after gtsft_sftsup. The rest is discussed after his quiz.
   **Ready to launch on East** (project root `~/brickgpt-project`; files sha-checked on the box 13:58 ET):
   - a. RFT control, after `queue_gtsft_sftsup` (markers `arm_gtsft_sftsup_prefix_ep4_DONE arm_gtsft_sftsup_prefix_ep4_FAILED`):
     `A_REF=AvaLovelace/BrickGPT SFT_LR=5e-5 SFT_EP=2 K=3 bash sft_support/run_if_time.sh rft_prefix_ep2 - rft_prefix_ep2 bash sft_support/arm_v5.sh rft_prefix_ep2 gtsft runs/guard_harvest/mix_prefix_only`
     = chosen-only NLL on the 284 prefix pairs (mix sha 4eefc46f, same on both boxes) from SFT, 36 steps (= DPO ep2). arm_v5.sh (b53bdab2) = arm_v4.sh + `--epochs ${SFT_EP:-1}` for gtsft. ~1.7 h, ~US$2.1.
   - b. Transfer, after a (markers `arm_rft_prefix_ep2_DONE arm_rft_prefix_ep2_FAILED`):
     `bash sft_support/run_if_time.sh transfer_v2 - prefix_ep4 bash sft_support/transfer_eval_v2.sh`
     = SFT / prefix (ep2) / prefix_ep4 on the 119 other-category prompts → runs/transfer/. Uses runs/final/data/eval_other.json (184b023c, copied 13:58) and merges prefix_ep4 from runs/guard_harvest/train/prefix_ep4 (adapter 4dfbf7c1, copied 13:58; the `prefix_ep4` arg puts models/prefix_ep4 on the NVMe). ~3 h, ~US$3.7.
   - c. Add `rft_prefix_ep2 runs/guard_harvest/eval/rft_prefix_ep2` to runs/clip_eval/render_queue.txt (after `sft`) so RFT gets CLIP scores; restart clip_dispatch if it has exited.
   - East then ends ~20:45 instead of ~17:00 (+~US$6; projection tonight ≈ US$112).
4. nightwatch freeze extension to Thu 12-03 23:00 ET: asked; waits for the owner's own message in the project thread (config unchanged).
5. Mac-free handover, S3 copy of project/ to s3://brickgpt-results-collector/mac/project/ (brief 18:49Z): **not run**, waits for the owner's own OK. Checked: the bucket is in our account; with the brief's excludes plus .venv/*, *__pycache__*, nightwatch/*.local* it is 8,681 files / 390 MB with a clean secret scan (the brief's list alone would upload the 1.7 GB .venv and 3 files holding the ntfy topic).
6. HOLD both boxes against the idle stop (brief 18:51Z): **not applied** (idle auto-stop still ON); waits for the owner's own message (it reverses the 17:53Z 'keep idle auto-stop on'; idle boxes cost ~US$1.2/h each). East would idle-stop ~18:15 ET at the earliest, West ~23:00.

## Handoff: tmux sessions and scripts (13:55 ET)
Each `queue_*` session is `sft_support/queue_after2.sh <previous session> "<markers>" <command>`: it starts the command after that session ends, if one of the markers exists and the GPU is free. A job that ends without a DONE/FAILED marker stops the chain behind it. Never edit a running script; to re-queue, stop only plain waiters, last first.
- **West** (running: queue_shape_prefix_ep8): → queue_gtsft_prefix_ep4 → queue_sftsup_mix → queue_dpo_prefix_131 → queue_estar_guard → queue_ep5_resume.
- **East** (running: queue_sft_support_131): → queue_gtsft_sftsup → queue_gate_sftsup_shape (`sft_support/gate_sftsup_shape.sh`: HOLD below 78/131). Plus clip_dispatch (`runs/clip_eval/render_dispatch.sh`, order in `runs/clip_eval/render_queue.txt`, each render by `render_guarded_v2.sh`; copies of both are in `project/clip_eval/`; exits after 45 idle minutes with nothing left; `touch runs/clip_eval/render_stop` ends it).
- Scripts (both boxes, `sft_support/`): arm_v2.sh (sha 4659f18b; sft/dpo/rpo/sft_then_dpo, resumable, EVAL_N); arm_v3.sh (ae2aefea; seed version: SEED, EVAL_SEED, MODEL_FROM; nothing queued uses it); arm_v4.sh (32f27e20; arm_v2 + kind gtsft with A_REF); arm_A.sh (f0e07625; arm_v2 variant for sft_support/sftsup arms); queue_after2.sh (d9aed1ad); run_if_time.sh v3 (772210e1; no job starts after 2026-12-03T23:00Z; puts new merged models on the NVMe, which is wiped when a box stops; .v1/.v2 kept); estar.sh / guard_estar.sh (E*+guard).
- Never relaunch sftsup_*, sft_support or gtsft arms with nightwatch's run_arm (arm.sh would train from sft_repair).

## Not queued
- Staged, not to be launched: mix_shape_offon_prefix (185 pairs, sha abdd6cd9…67a7).
- Seed runs (prefix_ep4_s1, prefix_ep2_s1, prefix_ep4_s2): removed until after the poster; scripts kept.
- #4 is held: see pending decision 1.

## Totals
- Today so far (13:30): ~US$9.
- Projected today: about US$25 (West ~17.6 + East ~7.0).
- Last night, watchdog estimates at stop: East ~US$16 (13.4 h), West ~US$20 (16.6 h).

## AWS spend to date (estimate, 12:41 ET)
Cost Explorer, the credit-balance API and the volume list are **not readable** with the `brickgpt` IAM user (AccessDenied; nothing was changed), so the **credit balance is not readable** (total credit US$270, cap US$250) (the owner can see it in the AWS console under Billing → Credits).
Method: running hours from each box's boot journal (since first launch) × (US$1.212 g5.2xlarge on demand + US$0.005 public IPv4), plus a 100 GiB EBS root volume per box (gp3 assumed, US$0.08/GB-month). Not included: anything else this IAM user cannot see (other or deleted instances, snapshots, other services, tax). Data transfer is within the free tier.

| Box | Running hours (since) | Compute + IPv4 | EBS |
|---|---|---|---|
| East | 48.4 h (11-27) | US$58.8 | US$0.74 |
| West | 21.2 h (11-29) | US$25.8 | US$0.24 |
| **Total to date** | 69.6 h | **≈ US$86** | |

- End of tonight (after today's queues): ≈ US$106.
- Per box-day: running 24 h ≈ US$29.5; at today's pace West (14.6 h) ≈ US$18, East (8.3 h) ≈ US$10; stopped ≈ US$0.27 (EBS only, billed while stopped).
- To Thursday night: both boxes 24/7 on Tue–Thu ≈ +US$177 → **≈ US$283 total (over the US$250 cap)**; today's pace ≈ +US$85 → ≈ US$192 total.
