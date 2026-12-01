# BrickGPT master results table (every arm we ran)

Updated 2026-11-30 11:40 ET. Results freeze: Mon 11-30, 11 PM ET.

**How to read it**
- Eval for every row: table + chair prompts, rejection sampling on, rollback OFF, one build per prompt.
- Seed 42 for every row, training and eval. The seed runs are on hold.
- **Stable@1:** % of builds that are connected and Gurobi-stable (tol 0, the upstream check).
- **Floating:** % of builds with any ungrounded part.
- **Long:** % of builds with more than 2× the GT bricks.
- **GT NLL Δ:** relative change in GT NLL per brick vs π_SFT. Above +2% is flagged.
- **R2:** chosen log-prob per brick falls below −0.5 in the post-training check.
- **⚠ 42:** only the first 42 of the 131 prompts were run, which biases the number. The references score much lower on
  these 42 prompts (prefix ep2: 28.6 on the 42 vs 44.3 on all 131), so a 42-prompt lead over a reference
  overstates the gain.
  - References on the same 42: π_SFT 7.1 · DPO local_m5 31.0 · DPO prefix ep2 28.6 · π_SFT+guard 11.9.
- **"—":** not measured.
- **Start models:**
  - π_SFT = the released BrickGPT.
  - sft_support = π_SFT after SFT on true support-brick targets.
  - sft_repair = π_SFT after SFT on guard-accepted bricks.
- **Pairs:**
  - DPO pairs are rollback pairs from π_SFT's own rollbacks, unless the method says otherwise.
  - local_m5 = the first 5 bricks after the branch point.
  - prefix = the whole continuation, with the stable prefix in the prompt.

## The table

| # | Start model | Method | Epochs / lr | Guard | Pairs / data | n | Stable@1 % [95% CI] | IoU | Floating % | Long % | GT NLL Δ | Status | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | **Full eval, 131 prompts (quotable)** | | | | | | | | | | | | |
| 1 | π_SFT | none | – | off | – | 131 | 13.7 [8.9, 20.7] | 0.173 | 83 | 5.3 | 0 (ref) | done | baseline |
| 2 | π_SFT | DPO local_m5 | 2 / 2e-4 | off | 283 | 131 | 38.9 [31.0, 47.5] | 0.175 | 53 | 3.1 | — | done | |
| 3 | π_SFT | DPO local_m5, shuffled labels (control) | 2 / 2e-4 | off | 283 (141 swapped) | 131 | 19.1 [13.3, 26.7] | 0.174 | 79 | 9.2 | — | done | label direction matters (vs #2 p = 5e-4) |
| 4 | π_SFT | DPO prefix | 2 / 2e-4 | off | 284 | 131 | 44.3 [36.1, 52.8] | 0.207 | 51 | 3.8 | — | done | vs #2 n.s. (p = 0.46) |
| 5 | π_SFT | DPO prefix | 3 / 2e-4 | off | 284 | 131 | 49.6 [41.2, 58.1] | 0.198 | 47 | 9.9 | +5.5% ⚠ | done | 42-prompt interim was 47.6 |
| 6 | π_SFT | DPO prefix | 4 / 2e-4 | off | 284 | 131 | **61.8** [53.3, 69.7] | **0.221** | **36** | 10.7 | **+16.6%** ⚠ | done | best Stable@1 so far, but most forgetting and more long builds |
| 7 | π_SFT | none | – | reject | – | 131 | 18.3 [12.6, 25.8] | 0.174 | 79 | 3.8 | 0 | done | guard alone (vs #1 +6/−0, p = 0.03) |
| 8 | π_SFT | DPO local_m5 | 2 / 2e-4 | reject | 283 | 131 | 40.5 [32.4, 49.0] | 0.182 | 52 | 1.5 | = #2 | done | guard adds +2/−0, n.s. |
| 9 | π_SFT | DPO prefix | 2 / 2e-4 | reject | 284 | 131 | 46.6 [38.2, 55.1] | 0.211 | 47 | 4.6 | = #4 | done | guard adds +3/−0, n.s. |
| 10 | sft_support | DPO local_m5 ("arm A") | 2 / 2e-4 | off | 283 | 131 | 45.8 [37.5, 54.3] | 0.145 | 51 | 3.1 | +2.9% ⚠ | done | vs #2 n.s. (p = 0.26); IoU drops (vs SFT −0.028, p = 0.001); 42-prompt interim was 45.2 |
| | **Running / queued, 131 prompts (times ET, from QUEUE.md 11:25)** | | | | | | | | | | | | |
| 11 | π_SFT | DPO prefix | 5 / 2e-4 | off | 284 | 131 | … | | | | | running | West, train + eval 11:03 → ~13:00 |
| 12 | sft_support | DPO prefix | 4 / 2e-4 | off | 284 | 131 | … | | | | | starting | East; same recipe as #6 except the start model. Reviewer's ETA ~12:45 |
| 13 | sft_support | DPO prefix | 2 / 2e-4 | off | 284 | 131 | … | | | | +3.2% ⚠ | queued | West 13:00–13:35; 42-prompt interim 28.6 (row 21) |
| 14 | sft_support | none | 1 / 5e-5 (SFT) | off | 593 support targets + 50% replay | 131 | … | | | | +0.2% | queued | West 13:35–14:20; 42-prompt interim 19.0 (row 18) |
| 15 | π_SFT | DPO prefix + guard | 3 / 2e-4 | reject | 284 | 131 | … | | | | = #5 | queued | West 14:20–16:20 (slowest) |
| | **First 42 prompts only (⚠ 42, biased)** | | | | | | | | | | | | |
| 16 | sft_repair | none | 1 / 2e-5 (SFT) | off | guard-accepted bricks + 50% replay | 42 | 9.5 ⚠ | 0.168 | 86 | 14.3 | −0.3% | done | audit: only ~9% of the targets actually ground the floating part |
| 17 | sft_repair | none | 1 / 2e-5 (SFT) | reject | same as #16 | 42 | 19.0 ⚠ | 0.157 | 76 | 11.9 | −0.3% | done | |
| 18 | sft_support | none | 1 / 5e-5 (SFT) | off | 593 support targets + 50% replay | 42 | 19.0 ⚠ | 0.164 | 76 | 9.5 | +0.2% | done | 11.9 floating bricks per build (pre-registered bar ≤ 6.8: fail); 131 eval = #14 |
| 19 | sft_support | none | 1 / 5e-5 (SFT) | reject | same as #18 | 42 | 21.4 ⚠ | 0.154 | 71 | 9.5 | +0.2% | done | |
| 20 | π_SFT (sft_feedback v1) | SFT with guard-feedback text in context | 1 / 2e-5 (SFT) | feedback | feedback examples + replay | 42 | 11.9 ⚠ | 0.112 | 88 | 23.8 | +0.6% | done | context contamination: 88 floating bricks per build |
| 21 | sft_support | DPO prefix | 2 / 2e-4 | off | 284 | 42 | 28.6 ⚠ | 0.208 | 64 | 9.5 | +3.2% ⚠ | done | 131 eval queued (#13) |
| 22 | π_SFT | DPO prefix, higher lr | 2 / 4e-4 | off | 284 | 42 | 38.1 ⚠ | 0.197 | 62 | 9.5 | +5.8% ⚠ | done | 131 eval cancelled 11:22 |
| 23 | sft_support | support-DPO (balanced mix) | 2 / 5e-5 | off | 566 = 283 local_m5 + 261 support brick + 22 support EOS | 42 | 11.9 ⚠ | 0.172 | 86 | 11.9 | +6.8% ⚠ | done | 19.6 floating bricks per build |
| 24 | sft_support | on-policy DPO prefix, half | 2 / 2e-4 | off | 56 (sft_support's own rollbacks, 75 captions) | 42 | 16.7 ⚠ | 0.183 | 81 | 9.5 | +0.2% | done | |
| 25 | sft_support | on-policy DPO local_m5, half | 2 / 2e-4 | off | 56 (same harvest) | 42 | 26.2 ⚠ | 0.164 | 71 | 9.5 | +0.1% | done | |
| 26 | sft_support | on-policy DPO prefix, full | 2 / 2e-4 | off | 118 (150 captions) | 42 | 16.7 ⚠ | 0.190 | 81 | 7.1 | +1.1% | done | |
| 27 | sft_support | on-policy DPO local_m5, full | 2 / 2e-4 | off | 118 (150 captions) | 42 | 23.8 ⚠ | 0.158 | 76 | 21.4 | +0.1% | done | |
| | **Trained, never evaluated, or failed** | | | | | | | | | | | | |
| 28 | π_SFT | DPO seq | 2 / 2e-4 | – | 284 | – | – | | | | — | not evaluated | mathematically identical to prefix (#4); merged weights differ by ≤ 3e-5 |
| 29 | π_SFT | DPO on a guard + rollback mix | 2 / 2e-4 | – | 1,982 = 283 local_m5 + 1,515 guard brick + 184 guard EOS | – | – | | | | — | stopped: R2 | chosen Δ per brick: local_m5 −4.10, guard EOS −8.21 (likelihood displacement); never evaluated |
| 30 | π_SFT | RPO (DPO + NLL, α = 1) on the same mix | 2 / 2e-4 | – | 1,982 | 42 | 0 builds | | | | +69.9% | failed | passed R2 (−0.43), but the eval hung on "501 attempts"; Ivan killed it |
| 31 | π_SFT | support-DPO | 2 / 2e-4 | – | 876 = 283 local_m5 + 547 support brick + 46 support EOS | 42 | 0 builds | | | | +303.8% | failed | R2 (local_m5 −4.96); eval run anyway, model collapsed |
| 32 | sft_repair, 1st try | SFT | 1 / 5e-5 | – | as #16 | – | – | | | | +2.6% | replaced | failed the 2% GT NLL gate, retrained at 2e-5 (#16) |
| 33 | sft_feedback v2 | SFT with feedback | 1 | – | feedback v2 | – | – | | | | +2.4% | stopped | stopped early on purpose (only 3 builds scored) |

## Not arms, but also run

- **Replication:** π_SFT on the first 50 of the 250 eval prompts (all categories): Stable@1 22.0%. The T4
  reference on all 250 prompts is 23.2%.
- **Gate 3 lr sweep:** DPO local_m5, accuracy on 57 held-out pairs: 5e-5 0.53 · 1e-4 0.61 · **2e-4 0.75** (picked) ·
  3e-4 0.74 · 5e-4 0.67 (R2). The shuffled control gives 0.42.
- **Harvests:**
  - Rollback, table + chair: 396 captions, tol 1e-6 → 940 rollbacks → 284 pairs.
  - Guard, small half: 223 captions → 1,642 brick pairs + 214 EOS pairs.
  - On-policy (sft_support): 150 captions → 118 pairs (the West half alone: 75 captions → 56 pairs).
- **CLIP eval (East, waiting to start):** renders and metrics first for GT, prefix ep4 and prefix ep2, then
  SFT, local_m5, ep3, arm A and ep5.
- **On hold:** seed runs prefix_ep4_s1, prefix_ep4_s2, prefix_ep4 with eval seed 43, and prefix_ep2_s1.
- **Proposed, not queued:**
  - Chosen-only SFT (RFT) on the 284 rollback pairs.
  - A rollback-ON eval.
  - The cross-category transfer test on the 119 other-category prompts. Its script is ready
    (`sft_support/transfer_eval.sh`), but there is no run on this Mac or in QUEUE.md.

## Sources

| rows | source on this Mac |
|---|---|
| 1–4, 7–9 | `project/runs/final/README.md`. Long % computed from `runs/final/*/per_sample.jsonl` vs GT; matches gp_summary for 1, 2, 4 |
| 5, 6, 10 | `project/runs/sync_20261130/*/runs/guard_harvest/eval/{prefix_ep3,prefix_ep4,sftsup_then_dpo}/gp_summary.md` |
| 16–27 | `project/runs/guard_harvest/{east,west}/eval/*_interim42/interim.md` and `project/runs/sync_20261130/*/eval/*_interim42/interim.md` |
| GT NLL, R2, pairs | `.../train/<arm>/gt_nll.json` and `pair_logp.json`; epochs and lr from `wrap_summary.json` argv; SFT lr from `log_history.json` |
| 11–15, on hold | `project/QUEUE.md` (11:25 ET) and the Reviewer thread (11:23 ET) |
| 30, 31 | `project/runs/overnight_20261130/east_status_reconstructed.txt` |
