# QUEUE.md（雲端 Controller 版，canonical）
更新：2026-12-01 00:27Z（11-30 7:27 PM ET）。Canonical copy：S3 `controller/QUEUE.md` + 呢個檔。Mac 版已停用。
規則：所有 queue 都係機上 `tmux` chain（`sft_support/queue_after2.sh` / `queue_after_sess.sh` + `run_if_time.sh`），唔靠 Mac。最後開新 GPU job：Thu 12-03 6 PM ET。Freeze：Thu 23:59 ET。
兩部機 `idle_stop_enabled: false`；Ivan 揀咗今晚 11 PM ET 開返（已排定）。

## East（us-east-1）
| # | tmux | job | ETA（ET，估計） |
|---|---|---|---|
| 1 | arm_gtsft_then_rft | gtsft_sftsup_prefix_ep4 **DONE** 4:21 PM：68/131 = .519 | – |
| 2 | – | rft_prefix_ep2 **DONE** 5:30 PM：33/131 = .252（vs SFT .137 p=.02；vs prefix ep2 .443 p=.001）。CLIP render 跑緊 | – |
| 3 | bon_full_east / bon_clip_full | BoN full N=8 share 0/2（225 prefixes，3 workers），7:16 PM 開始；bon thread 負責 | 約 1:15 AM 完 |
| 4 | ep5_after_bon | prefix_ep5：7:10 PM 喺 96/131 俾 nightwatch hang rule 停咗（32 min 冇新 build，冇 crash）；等 bon/ep2/RELEASE_GPU_<host>（BoN sampling+DPO+eval 用完 GPU）先由 96 resume | 之後 +約 1h |
| – | clip_dispatch | render 緊 rft_prefix_ep2；之後 gtsft_prefix_ep4（已由 West copy 過嚟）、prefix_ep5 | – |
| – | clip_dispatch | CLIP：sftsup_prefix_ep4 / sft_support / shape_prefix_ep8 全部 DONE（results_*）。之後自動 render rft_prefix_ep2、gtsft_sftsup（eval 期間）。West 嘅 arm 要先將 generations copy 去 East | – |
| – | （冇） | transfer_v2：**PAUSED**（部分 output 喺 runs/transfer/）。Ivan 講先再排。 | – |
注意：waiter 唔可以叫 `queue_*` / `gtsft*` / `sftsup_*` / `sft_support*`，否則 render_dispatch.sh 當部機 busy 唔 render。

## West（us-west-2）
| # | tmux | job | ETA（ET，估計） |
|---|---|---|---|
| 1 | – | sftsup_mix_prefix_ep3 **DONE** 4:06 PM：76/131 = .580 | – |
| 2 | – | gtsft_prefix_ep4 **DONE**：75/131 = .573（prefix_ep4 .618） | – |
| 3 | – | best-of-N 20-prefix pilot **DONE**（sampling + CLIP） | – |
| 4 | n8_full_west / n8_clip_west | BoN full N=8（pilot extension → share 1/2），7:17 PM 開始（Ivan：插隊）；bon thread 負責 | 約 1:15 AM 完 |
| 5 | estar_after_bon | ep4+guard **暫停喺 47/131**；等 bon/ep2/RELEASE_GPU_<host> 先 resume | 之後 +約 1.5h |
| 4 | – | prefix_ep5 → **搬咗去 East**。West 做完 estar_guard 就留空（可能 repair-DPO） | – |

## 已刪除（Ivan 20:47Z：sft_support 線冇用）
- West：sftsup_then_dpo_prefix eval（queue_dpo_prefix_131）、sft_support_rejguard（queue_sftsup_rejguard）— 未開始，只刪 waiter。
- East：sftsup_shape gate（本身已 HOLD 退出）；render_queue 註銷 armA、sftsup_shape_prefix_ep8。

## 已預留（Ivan 批咗；由「Build best-of-N re-rank DPO pairs」thread 負責，其他 GPU job 唔好擠入嚟，要先問嗰個 thread）
- East：`bon_ep2_east`，ep5_east 完咗之後即刻開始；3 workers，約 3–4h，output 喺 ~/brickgpt-project/bon/ep2/。而家另外跑緊細嘅 `bon_smoke` test。
- West：`bon_ep2_west`，ep4+guard 完咗之後開始，3 workers，約 3–4h；ep2 model 正 copy 緊去 West。
- 之後：CPU re-rank → DPO arm `bon_ep2`（由 ep2 開始）→ 131 eval。
- ~~West CPU：LLM repair v4 pilot~~ **已停**（Ivan 7:24 PM：所有資源先畀 Best-of-N DPO）。
- 注意：bon 開始之前要確認冇 CLIP render 跑緊（clip_dispatch 會趁 GPU 空嗰陣開 render_all.py），已經通知咗 bon thread。

## 已完成（今日）
- East：sft_support（131）DONE；sftsup_prefix_ep4 DONE（71/131 = 54.2% tol0）
- West：shape_prefix_ep8 DONE 19:14Z（gp_summary.md）；prefix_ep4、sftsup_then_dpo DONE

## 事件
- 19:20Z bug：arm_v4/v5 `case` 入面 `*)` 排喺 `gtsft)` 前 → 所有 gtsft arm 即刻 FAILED。修正版 `arm_v5b.sh`（原檔冇郁），舊 marker 改名 `*_FAILED.casebug`，3 個 arm 重新排隊。

## 等 Ivan / Lead 決定
- CLIP-filtered DPO：Lead 話唔做。
- sftsup_shape：HOLD。
- PLAN_4DAY.md：DRAFT，未批。
- Mac project/ 上 S3：等 Ivan 講。

- 2026-12-01 02:54Z: East BoN sampling DONE_full (02:46Z) + CLIP stream done; East GPU idle awaiting BoN DPO; ep5_after_bon waits RELEASE_GPU. West still sampling (n4_r2_west). Audits: tally 32/37 (b04 0/1, b05 2/3).
- 2026-12-01 02:55Z: ep5 RESUMED on East now (BoN thread OK; East free until ~03:20Z pair build). tmux ep5_resume; ETA ~03:30Z; BoN DPO on East waits arm_prefix_ep5_DONE.
- 2026-12-01 03:15Z: ep5 slow (96/131; 35 left incl degenerate 450-brick builds), ETA 04:00-04:30Z. Told BoN thread: kill ep5_resume when BoN DPO ready (resumable), Controller requeues after RELEASE_GPU.
- 2026-12-01 03:16Z: ep5 KILLED again at 96/131 (BoN thread: rem_east = last 45 round-1 prefixes first, Ivan wants all 245). Requeued tmux ep5_after_bon2 (sft_support/ep5_wait2.sh) behind RELEASE_GPU East (~2 AM ET = 07:00Z) + empty GPU.
- 2026-12-01 03:17Z: Ivan: ONLY BoN now. prefix_ep5 CANCELLED (waiter ep5_after_bon2 killed, render entry removed, partial 96/131 kept). prefix_ep4_rejguard CANCELLED (waiter estar_after_bon killed, partial 47/131 kept). Both boxes BoN-only until Ivan says otherwise.
- 2026-12-01 04:01Z (11 PM ET): nightwatch idle_stop_enabled=true on East+West again (Ivan chose 11 PM ET). Boxes now auto-stop when idle.
- 2026-12-01 06:26Z: BoN DONE/stopped by Ivan (RELEASE_HOLD 06:22Z, partial bonAS eval kept). Both boxes idle; clip_dispatch stopped (render queue all done). idle_stop on → boxes auto-stop ~30 min idle. Controller check chain ended.
- 2026-12-01 06:28Z: CORRECTION: tonight continues. Boxes handed to plan thread (harvest speed-ups → new-caption harvest → A/A-ctrl training). nightwatch HOLD until 10:30Z both boxes. Controller resumes 30-min checks.
- 2026-12-01 07:26Z: ep4 seed-2 replication (ep2→ep4 prefix-DPO, same data/config, new seed; arm_v2.sh DPO_EP=4, train seed not exposed in arm_v2 — needs a seed flag) DEFERRED by Ivan to Thu evening. Must START by Thu 6 PM ET (run_if_time last-start 23:00Z) to finish ~2–3 h. East after A/A-ctrl: wait for Fable thread.
- 2026-12-01 07:29Z (Fable plan, Ivan delegated overnight): East queued harvest2 h2ep2 share 0/2 (West = 1/2; FAST=1 K=4 N=2, same pool/model/sampler sha) behind nw-h2b (trainA) + nw-h2c (after_cross) via tmux h2east_wait (harvest2/h2_east_after_A.sh; touch harvest2/PAUSE_east to skip). Later: pause East harvest for shape-cut pilot on Fable go. West harvest until Wed 06:00 ET. Seed-2: UNSCHEDULED, Ivan decides Thu evening.
- 2026-12-01 07:30Z PENDING (on Fable go): pause East harvest (touch harvest2/PAUSE_east + stop h2ep2 East cleanly) → FVB pilot: resample N=4 per cut prefix with ep2 (first 10 cuts N=6), same sampler/settings/logging as harvest2, DeepSeek-score siblings. Cut list from shape-cut thread cmsg_01KZdYiNZp59xG2wsZANdUir12UBjRWnmFsuMRJJfD4a5w (may ask CPU Gurobi prefix scan; never disturb GPU). Gates: >=40% cuts give qualified chosen, >=30 pairs/box-h, chosen never truncated, chosen/rejected brick ratio 0.8-1.25. Report to Fable.
- 2026-12-01 07:32Z Fable: East order = harvest2 filler → FVB pilot (on go) → FVB training. NO A dev131 / A-full unless Fable says (idle GPU only). Verified trainA.sh/after_cross.sh do not auto-run dev131.
- 2026-12-01 07:45Z: A closed (gate failed, Fable). East: FVB pilot running since 07:37Z (tmux fvb_pilot_east, harvest2/fvb_then_h2.sh: pilot → PILOT_DONE + S3 → resume h2ep2 0/2). Prefix check 25/50 fail (mostly floating), report only. harvest2/ added to 15-min S3 cron both boxes (key <box>/fs/home/ubuntu/brickgpt-project/harvest2/). train_dpo.py sha d6776365… saved code_snapshots/. West: harvest nw-h2 + nw-h2b.
- 2026-12-01 08:33Z: FVB pilot DONE (54.7 min, 300 samples, 329/box-h; eos 233/height 55/cap 12; stable+eos 96; cuts w/ >=1 stable+eos 30/50 [prefix ok 20/25, fail 10/25]). Reported to Fable. East h2ep2 0/2 resumed 08:32Z.
- 2026-12-01 08:50Z: Fable 2 (thread cmsg_01KZdYiNZp59xG2wsZANdUir3oDGvaxrHEmcuVt1hCBNHP) now lead. ep4 calib done (chosen -0.0034/tok). East: tmux p2_east = pilot 2 (Gurobi check → *_clean → chairs+tables N=4 K=2 each, tables --height_over 99) → P2_DONE + S3 → h2ep2 0/2 N=1. West: h2ep2 1/2 restarted N=1 (tmux h2n1_west) 08:47Z. h2_run.sh EXTRA_ARGS sha bbcfa1e5….
- 2026-12-01 09:09Z Fable 2: keep pilot 2 tables UNCAPPED (no restart). In final report confirm per-sample max height derivable (prefix_txt in pool + continuation_txt; events sample_end has full build; z = 3rd coord, height = max z + 1).
- 2026-12-01 09:44Z: FVB pilot 2 DONE (3247 s, 272 samples; chairs 168 eos161/h7 stable+eos 69; tables 104 eos100/cap4 stable+eos 42; tables/chairs s 1.43x). Reported Fable 2 + DSG + gates. East h2ep2 0/2 N=1 resumed 09:43:50Z (tmux p2_east). West h2ep2 1/2 N=1 (h2n1_west). HOLD both to 13:30Z.
- 2026-12-01 09:58Z FVB FULL RUN (Fable 2 standing order): East daemon tmux fvbfull_east (harvest2/fvb_full_daemon.sh; inbox fvb_full/inbox; STOP via touch fvb_full/STOP) → per batch check/clean/sample N=4 → S3 east/fs/.../harvest2/fvb_full_bNN_* + fvb_full/ → resume h2ep2 0/2 N=1 (tmux h2n1_east). Controller relay: scratchpad/full/relay.sh every 20 min. b01 started 09:57Z. West h2ep2 1/2 N=1. Training only on Fable 2 go (check 17:00Z).
- 2026-12-01 10:05Z: East CPU prefix scan b01 started (tmux fvbscan_east, nice 10, 2 procs; harvest2/fvb_scan.py): 15 cut-finder builds + 7 dropped-prefix sources. Rule: longest grounded (z=0 base, no floating, no collision) Gurobi tol0-stable prefix; layers top-down then brick refine. Output fvb_scan/fvb_scan_b01_{chairs,tables}.jsonl → notes/shape_cut/. GPU sampling of scan cuts needs Fable 2 go.
- 2026-12-01 10:27Z: Fable 2 GO: sample scan b01 (19 cuts) right after fvb_full_b01, N=4 same settings, tags fvb_scan_b01_{chairs,tables}. Mechanism: fvb_full/STOP so daemon exits after b01; tmux scanb01_east (harvest2/scan_b01_after_full.sh) samples, stats fvb_scan/b01_sample_stats.json, S3, then restarts daemon unchanged. No scan batches after b01 until Fable 2 confirms the scan mini-pilot gate.
- 2026-12-01 10:53Z: Fable 2 standing GO for scan batches (gate passed 8/17). Daemon v2 (scan queue fvb_scan/queue/) swaps in after flagged b02 via STOP + tmux swapv2_east. harvest2/scan_queue.sh bNN (tmux scanq_bNN) scans candidates+dropped sources after the bNN check and queues them. FVB training staged on both boxes (harvest2/train_fvb.sh, fvb_dlogp_epochs.py), NOT run (needs Fable 2 go).
- 2026-12-01 11:58Z: dev131 eval staged (harvest2/dev131_eval.sh + dev131_drift.py, both boxes; upstream sampler = ep2 stored run). Not run.
- 2026-12-01 11:57Z: Fable 2 HOLD on scan sampling (b02 scan 3/19 cuts with pair, ~15 pairs/box-h). East fvb_scan/queue chmod a-w so scan_queue.sh can't queue; CPU scans continue into fvb_scan/. Undo: chmod u+w + cp fvb_scan/fvb_scan_bNN_{chairs,tables}.jsonl into queue.
- 2026-12-01 11:58Z: scan line stopped for good (Fable 2 + red team). scanq_b03 killed; scan files kept (East fvb_scan/, S3, notes/shape_cut/fvb_scan_*).
- 2026-12-01 12:31Z: Fable 2: West samples flagged b04 (48+28). b04 NOT relayed to East (in relayed.txt). West tmux fvbwest: harvest2/west_batch.sh b04 guard (guard = re-sample East b03 n0243f552770__0phys_0 + n03a6349d54e__0phys_0, must match brick-for-brick; FAIL → West harvest resumes, East takes b04), then check+sample+stats+S3 (west/fs/.../fvb_full, harvest2/fvb_full_b04_*), then restarts h2n1_west.
- 2026-12-01 12:32Z: West guard PASS (2/2 brick-for-brick vs East). West sampling b04. Routing rule (Fable 2): later batches to whichever box frees first; keep ≥1 box harvesting. West batches: harvest2/west_batch.sh bNN (tmux fvbwest), DONE marker S3 west/fs/.../fvb_full/bNN_DONE.
- 2026-12-01 14:20Z: Fable 2 GO: FVB training it1_1418 on West (tmux train_it1, harvest2/train_it1.sh → train_fvb.sh FVB_phys+stab_h2, 190/190 pairs, ep2 init/ref, 6 ep, rpo 1.0) + per-epoch Δlogp (+ stab_h2 on fvb_heldout). West harvest paused; resumes at end. Out runs/fvb_train/it1_1418 → S3 west/. No merge/dev131 until Fable 2 picks checkpoint.
- 2026-12-01 14:58Z: it1_1418 done (34 min). Results notes/fvb_full/train_it1_1418/results/. Only ep1 passes the 1.5× ep4 chosen-Δlogp bar (−.0051); eval loss min FVB ep4 .717, stab ep3 .742. Awaiting Fable 2 checkpoint pick. b06 relayed to East 14:29Z.
- 2026-12-01 15:12Z it2_lr5e5 training started West (tmux train_it2; harvest paused; ETA ~15:55Z; then merge 1 ckpt on Fable 2 pick → dev131).
- 2026-12-01 15:30Z DUP BUG fixed: h2_sample.py done-set was per-worker + claims released on restart → after each FVB pause workers redid finished prefixes (same seed = identical dup rows). S3 h2ep2: 2914 rows / 1768 unique; East since ~14:26 produced only dups. Patched both boxes (done = union of samples_*.jsonl in dir; backup .bak_nodupfix; sha 2b1085ee), East harvest restarted 15:29Z (done 392). West picks it up after it2.
- 2026-12-01 15:55Z it2_lr5e5 DONE (West). results → notes/fvb_full/train_it1_1418/results_it2/ (it2_summary.json). 12 epoch ckpts + finals on S3 west. West harvest resumed 15:55Z with dup-fix (done 1376). Awaiting Fable 2 ckpt pick → merge → dev131.
- 2026-12-01 16:00Z Fable 2 GO dev131 fvb_it1_e2 (FVB_phys it1 ckpt-24, gate-failed diagnostic). Harvest STOPPED both boxes for good + East FVB daemon stopped (fvb_full/STOP). Merged fp32 on West → runs/fvb_eval_models/fvb_it1_e2 weights sha 3a19700e…, copied to East (sha verified). 16:02Z 5-caption match check (tmux match5 both).
- 2026-12-01 17:08Z dev131 fvb_it1_e2: stable@0 .603 (ep2 .443, +38/-17 p=.0065), @1e-6 .702 (.489, +42/-14 p=.0002); fill .472 vs GT .320 (fill>GT+.1 58% vs ep2 24%). HOLD both → 21:30Z. Files notes/fvb_full/dev131_fvb_it1_e2/.
- 2026-12-01 17:11Z Fable 2: FVB fails densification guard; no more FVB GPU. densguard analysis (ep2/ep4/fvb_it1_e2) → notes/fvb_full/dev131_fvb_it1_e2/. Final S3 sync both boxes OK 17:09Z. BOTH INSTANCES STOPPED (stop issued 17:10:55Z). Stay stopped until Ivan or Fable 2 asks.
- 2026-12-01 18:08Z dev131 stab_h2_it1_e2 (it1 stab_h2 ckpt-24, sha d1b793db; Ivan stability-only arm) gen both boxes; match 5/5. East start hit InsufficientCapacity 17:47–18:01Z. West self-powered-off 17:50Z by /etc/cron.d/auto_shutdown (30 min idle, ignores nightwatch HOLD) → touch ~/KEEP_ALIVE (3h) both. Do NOT stop boxes after (Fable 2).
- 2026-12-01 18:20Z Fable 2 GO fvb_fill (128/42 pairs, 9 ep, eval ckpt-24 → fvb_fill_s24 'post-hoc fill-balanced arm'). West tmux train_fill (harvest2/train_fill.sh) waits for idle GPU after stab_h2 gen, then train → merge → S3 → Δlogp. Then dev131 + 5-model densguard.
- 2026-12-01 19:05Z stab_h2_it1_e2 dev131 DONE: (a) .458/.550 vs ep2 n.s.; dense 58%; (b) .183/.206 worse p=.0008. Files notes/fvb_full/dev131_stab_h2_it1_e2/. fvb_fill trained 18:32–18:49Z, merged fvb_fill_s24 sha 71e21cb1; match5 → dev131 both boxes (chain dev/chain_fill.sh).
