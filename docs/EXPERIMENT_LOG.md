# Experiment log: BrickGPT rollback distillation via DPO (Ivan: feedback + training, RQ2–3)

A running lab notebook, not the report. Add one row per run **as it happens**. Each row records the
**git commit hash** it ran from (`git rev-parse --short HEAD`), so every number can be reproduced.
The Method / Experiments / Compute sections of the final report are written from this file.
AI use is logged separately in `AI_USE_LOG.md`, and entries there should match the runs here.

---

## 1. Setup / environment

| Field | Kaggle (midway) | EC2 (final) |
|---|---|---|
| Instance | Kaggle notebook | g5.2xlarge (us-east-1, ~$1.21/h on-demand) |
| GPU | Tesla T4 (sm75, 16 GB), fp32 | A10G (24 GB), bf16 |
| Python | 3.13 (Kaggle image) | 3.11 (uv) |
| torch | Kaggle default | from `uv.lock` |
| transformers | `>=4.56.2,<5` (v5 breaks brickgpt `llm.py`) | 4.57.6 (`uv.lock`) |
| trl | 1.18.2 | 1.18.2 |
| peft | latest at run time (torchao uninstalled) | from `uv.lock` |
| numpy | Kaggle default | `>=2` via `[tool.uv] override-dependencies` |
| brickgpt | git `9c53c7cb65f9de0df89562cc74b2d2e270fbcab4` | same |
| Eval prompts | BrickGPT-experiments `7c3cce4` `eval_dataset.json` (250) | same (`data/eval_dataset.json`) |
| Base model | `unsloth/Llama-3.2-1B-Instruct` mirror + `AvaLovelace/BrickGPT` LoRA, merged locally (meta-llama access pending) | TODO: mirror or meta-llama? |
| Gurobi | not used for generation (No RS / no RB) | WLS Academic license |
| Seed | 42 (generation), 0 (DPO) | same |

**Must say in the report:** base weights came from the ungated mirror (same Llama 3.2 Community License).

---

## 2. Data

Pipeline: captions (`select_captions.py`, stratified) → sample builds with π_SFT, RS on / RB off
(`sample_sequences.py`, Gurobi label per build) → log every rollback (`rollback_logger.py`, *team-written*)
→ pairs (`build_pairs.py`, *team-written*) with IoU filter.

| Format | chosen / rejected | File | # pairs | Notes |
|---|---|---|---|---|
| seq | full stable build vs full unstable build, same caption | `data/pairs_seq.jsonl` | TODO | DPO-seq baseline |
| prefix | prefix P + rest of y_w vs P + rest of y_l (BrickDPO-style) | `data/pairs_prefix.jsonl` | TODO | |
| local (m=5) | P + next m bricks of y_w vs P + next m of y_l, no EOS | `data/pairs_local_m5.jsonl` | TODO | **main method** |
| synthetic | real build vs same bricks lifted into air | `data/synthetic/` (64) | 64 | pipeline check only, NOT a result |

Pair yield (pairs / caption): TODO after EC2 Stage 3 (Gate 3). Matched budgets planned: 500 / 1k.

---

## 3. Hyperparameters (defaults in `train_dpo.py`)

| Param | Default | Pipeline check (midway) | Notes |
|---|---|---|---|
| β | 0.1 | 0.1 | |
| lr | 5e-6 | **5e-5** | 5e-5 only so the loss visibly moves in 30 steps; real runs use ~5e-6 |
| epochs / max_steps | 1 / -1 | max_steps 30 | |
| batch × grad_accum | 4 × 4 | 2 × 2 | |
| max_length | 4096 | 2048 | ~10 tokens/brick |
| LoRA | r=32, α=16, q_proj + v_proj | same | fresh LoRA over merged BrickGPT, π_ref = π_SFT |
| precision | bf16 on sm≥80, fp32 on T4 | fp32 (T4) | TRL chunked-logprob needs sm80 for half |
| seed | 0 | 0 | |

---

## 4. Run table (one row per run, newest at the bottom)

| Date | Run name | Commit | Where / GPU | Config | Train result (loss, reward margin) | Eval (valid / stable / n) | Time | Cost | Issues / notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-20 | `norsnorb_250_s42` | pre-repo (Kaggle notebook) | Kaggle T4 | BrickGPT (mirror merge), No RS / no RB, seed 42, 250 prompts | – | **valid 36.4%** (95% CI ≈ 30.4–42.4%), n=250; paper 37.2%. Stable: pending Elwin's Gurobi eval | 35.7 s/build (mean of all 250); 230 new builds in 8,335 s ≈ 2.3 h | $0 (Kaggle) | mean 118.1 bricks/build. 20 builds from timing test A1 + 230 from A2 |
| 2026-11-20 | `dpo_check_seq` | pre-repo | Kaggle T4 fp32 | synthetic 64 pairs, β 0.1, lr 5e-5, 30 steps | loss 0.693 → ~0.50 | – | ~7 min | $0 | pipeline check only |
| 2026-11-20 | `dpo_check_prefix` | pre-repo | Kaggle T4 fp32 | same | loss 0.693 → ~0.50 | – | ~7 min | $0 | seq == prefix curves by construction (synthetic pairs) |
| 2026-11-20 | `dpo_check_local_m5` | pre-repo | Kaggle T4 fp32 | same, m=5 | loss 0.693 → ~0.55 | load check: merged LoRA generates, 4/5 builds differ from base | ~7 min | $0 | |
| 2026-11-27 | `smoke_test` | folder copy 2026-11-27 (pre-repo) | EC2 g5.2xlarge A10G | RS on, RB off vs RB on, 1 caption | – | RB off: 115 bricks, unstable; RB on: 68 bricks, 1 rollback, **stable** | 59.3 s / 71.1 s (182 s total incl. download) | ~$0.06 | Gurobi WLS Academic confirmed; harmless PEFT/Triton warnings |
| 2026-11-28 | `brickgpt/rs_first50_s42` | same | EC2 A10G, 3 shards | BrickGPT, RS on / RB off, seed 42, first 50 eval prompts | – | **Stable@1 22.0%** (11/50, Wilson 95% CI 12.8–35.2%); matches T4 RS-only 23.2% (n=250) | wall 24.5 min (~29 s/build effective; per-process mean 82.9 s, median 63.2 s, max 302.5 s @ 524 bricks) | ~$0.50 | 0 errors; peak GPU 18.2/23 GB; mean 131.3 bricks. 250 prompts ≈ 2 h at this rate |
| 2026-11-28 | `memtest_{local_m5,prefix,seq}` | same | EC2 A10G bf16 | synthetic pairs, bs 4 × ga 4, 10 steps | loss ≈ 0.69 (ln 2) start, no OOM | – | 76 s / 129 s / 134 s | ~$0.12 | peak 8.0 / 9.1 / 8.7 GB. seq & prefix same num_tokens (same forward length). Synthetic max 200 bricks; real builds up to 524 bricks (~5k tokens > max_length 4096) → recheck memory/truncation with real pairs |
| | | | | | | | | | |

---

## 5. Decisions (why, with date)

- **2026-11-20** — Base weights from `unsloth/Llama-3.2-1B-Instruct` + BrickGPT adapter merged locally, because meta-llama access was still "awaiting review". Report must disclose.
- **2026-11-20** — Backup baseline is No RS / no RB on Kaggle T4, because it needs no Gurobi at generation time and costs $0.
- **2026-11-20** — Pipeline check lr = 5e-5 (10× the real default) so 30 steps show a visible loss drop. Not a tuned value.
- **2026-11-20** — T4 runs in plain fp32: TRL's chunked-logprob kernel does half→fp32 GEMMs that need sm80.
- **2026-11-27** — Pin `transformers>=4.51,<5` (v5 `apply_chat_template` returns BatchEncoding, breaks brickgpt `llm.py`); override numpy to `>=2` (brickgpt's `numpy<2` is only for bpy rendering, which we never import; pyarrow/datasets need numpy 2).
- **2026-11-27** — Personal repo `brickgpt-dpo` (private) as the single source of truth for training code; team repo gets PRs of what's needed.
- **2026-11-28** — EC2 uses gated `meta-llama` base (Ivan has access), not the mirror. DPO memory fits at bs 4 × ga 4 for all variants on A10G.
- **2026-11-27** — EC2 plan: 3 processes per GPU via `--shard/--num_shards` (decoding leaves the A10G mostly idle, ~2.5–3× throughput at same $/h). See `EC2_RUNBOOK.md`.

---

## 6. Cost tracker (team budget $300 total)

| Date | What | Hours | $ | Running total |
|---|---|---|---|---|
| 2026-11-20 | Kaggle baseline + DPO check | ~3 | 0 | 0 |
| 2026-11-27/28 | EC2 Session 1: setup, dry run, smoke test, baseline first50, DPO memtest (incl. ~10 min wasted on apt lock) | ~2.5 (est.) | ~3 (est.) | ~3 |
| | | | | |
