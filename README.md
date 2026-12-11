# Bricks That Don't Fall Over: rollback-prefix DPO for BrickGPT

CMU 10-423/623/723 Generative AI, Fall 2026, course project. Team: Megha Narayanan, Elwin Li, Ivan Lok.

[BrickGPT](https://github.com/AvaLovelace1/BrickGPT) turns a text prompt into a LEGO build, one brick at a time.
It gets stable builds by checking physics with a Gurobi solver at inference time and **rolling back** to the
last stable prefix when a build would fall. We distill that test-time search into the model. Each rollback gives
a preference pair: the same prefix, a continuation that falls (rejected), and the continuation BrickGPT finally
kept (chosen). We train with **DPO** (and **LD-DPO**, a length-desensitized variant) on these pairs, then sample
**with rollback off** and measure how often the first sample is stable (**Stable@1**), plus prompt fidelity
(CLIPScore and a DSG question checklist).

Main result (dev131, 131 chair/table prompts, one sample each, rollback off): Stable@1 rises from .137 (SFT) to
.702 (LD-DPO, 72 steps). CLIPScore stays flat, and the DSG fidelity score drops, mostly on builds that still fall.
See [`results/final_measurements/final_table.md`](results/final_measurements/final_table.md).

> **Data is not in this repository** (course rule: code only). Captions come from the public
> [StableText2Brick](https://huggingface.co/datasets/AvaLovelace/StableText2Brick) dataset. Harvest logs, pairs,
> generations and checkpoints stayed on our machines / S3. Small result tables that back the report's numbers are kept
> under `results/`.

---

## Repository map

```
src/brickrl/            Core package (pip-installable, see pyproject.toml)
  rollback_logger.py      Harvest: BrickGPT with rollback ON, logs every attempt, cut point and solver label
  rollback_logger_fast.py   same + --fast (fast sampler); used for the later harvests
  build_pairs.py          Rollback logs -> DPO pairs (prefix / local-m / sequence), voxel-IoU filter
  pair_quality.py         Pair sanity checks (credit assignment, token lengths)
  train_dpo.py            DPO on a fresh LoRA over BrickGPT (TRL DPOTrainer, BrickGPT chat format, pi_ref = SFT)
  run_baseline.py         Evaluation sampler: BrickGPT on eval prompts, rollback OFF (same output layout as upstream)
  run_baseline_fast.py      same + --fast (fast sampler)
  stability_tol.py        Gurobi stability with an explicit force tolerance (tol 0 and 1e-6)
  classify_failures.py    Stable / floating / physics failure per build, exact McNemar tests
  connectivity_guard.py   Floating-brick guard (used by the "guard" variants)
  guard_harvest.py, run_guarded.py   guard variants of harvest / eval
  sample_sequences.py, select_captions.py, make_synthetic_pairs.py, smoke_test.py, io_utils.py   helpers
fast_sampler/           Drop-in fast BrickGPT sampler (same RNG stream as upstream) + equivalence test
harvest2/               Job scripts for the Dec 1-3 runs: LD-DPO training, dev131/dev2/devcat evals,
                        multi-category harvest + pairs, rollback-on eval (RQ5), SFT2 harvest
runs/<stage>/scripts/   Job scripts for the Nov 28-30 runs, at the same paths they had on the GPU boxes
  harvest_tc/             main chair+table harvest
  gates_pilot/            pair building (d_build_pairs.sh) and the training wrapper (train_wrap.py)
  final/                  pair prep, training of DPO-local / shuffled / prefix (DPO-36/72), evaluation, summary
  gates34/                LoRA merge
data/make_devcat.py     Builds the devcat set (19 non-chair/table categories)
fresh_test/             Builds the final test set (make_fresh_test.py) and dev2 (make_dev2.py)
dsg/                    DSG fidelity metric: question generation, voxel views, DeepSeek / Gemini judges
clip_eval/              CLIPScore on Cycles renders (BrickGPT's official metric code + our runner)
results/
  final_measurements/     Report's main table: Stable@1, CLIP, DSG per model (make_final_table.py, dsg_by_stability.py)
  dev131_dec2/, devcat_dec2/, per_prompt/   per-model summaries for dev131 and devcat
  final_test/             sealed final test (fresh_test_200): Stable@1 table, labels, generations
  final_test_dsg/         final test fidelity: DSG (DeepSeek + Gemini) and CLIPScore, stats.py
  fresh_cat/              held-out other-category test (127 captions, 14 categories): Stable@1
  fresh_cat_dsg/          fresh_cat fidelity: DSG (v1, and v2_neutral = category-neutral questions) and CLIPScore
poster/                 Poster tables (T1, T2) and their code; poster/code/fillctl.py = fill-controlled Stable@1
analysis/figures/       Scripts for poster/report figures (as run; input paths are hard-coded)
experiments/            Code for variants reported as negative results (best-of-N, FVB, guard SFT, RFT)
scripts/                Box setup, auto-shutdown, CPU dry run, logger acceptance test, LoRA merge helper
tests/                  Unit tests (CPU only)
team_eval/              Midway evaluation pipeline (Elwin): per-sample eval, bootstrap CIs, replication tables
notebooks/              Midway Kaggle notebooks (baseline replication + DPO pipeline check)
docs/                   EC2 runbook, AWS cost safety, Kaggle notes, experiment log
AI_USE_LOG.md           Running log of AI use
```

## Where each part of the report lives

Line numbers refer to this commit.

| Report part | Code |
|---|---|
| Harvesting rollback pairs (Sec. 4) | `src/brickrl/rollback_logger.py` l. 67-172 (`LoggingBrickGPT`); job: `runs/harvest_tc/scripts/driver.sh` |
| Pair construction (prefix pairs, IoU filter) | `src/brickrl/build_pairs.py` l. 94-151 (`build_prefix_pairs`), 67-85 (`voxel_iou`), 165-187 (`to_prefix` / `to_local`); job: `runs/gates_pilot/scripts/d_build_pairs.sh`, `runs/final/scripts/prep_final.py` |
| DPO objective, BrickGPT token format | `src/brickrl/train_dpo.py` l. 66-89 (tokenization), 108-125 (LoRA + `DPOConfig`) |
| DPO-36 / DPO-72, DPO-local, shuffled-label control | `runs/final/scripts/final_train.sh` -> `runs/gates_pilot/scripts/train_wrap.py` -> `train_dpo.py` |
| **LD-DPO** (main model, LD-DPO-72) | `harvest2/train_wrap_ld.py` l. 5-13 (sets TRL `ld_alpha = 0.5`, nothing else changes); job: `harvest2/ld_job.sh` |
| Stability label, tol 0 / 1e-6 | `src/brickrl/stability_tol.py` l. 76-90 (`scores_at_tol`) |
| Stable@1, failure types, McNemar | `src/brickrl/classify_failures.py` l. 45-115 |
| Evaluation sampler (rollback off) | `src/brickrl/run_baseline.py` l. 40-101; fast variant `fast_sampler/fast_sampler.py` l. 26-135 + `src/brickrl/run_baseline_fast.py` |
| dev131 / dev2 / devcat evaluation jobs | `harvest2/dev131_eval.sh`, `harvest2/dev2_eval_v2.sh`, `harvest2/devcat_eval.sh` + `devcat_sum.py` |
| Evaluation sets | `fresh_test/make_fresh_test.py` (final test), `fresh_test/make_dev2.py`, `data/make_devcat.py` |
| Density / drift metrics (dense, fill, height) | `harvest2/dev131_drift.py`, `harvest2/rftnd_densguard.py` |
| Fill-controlled Stable@1 | `poster/code/fillctl.py` l. 50-79; table `poster/T2_fill_controlled.md` |
| Fidelity (RQ4): CLIPScore | `clip_eval/` |
| Fidelity (RQ4): DSG checklist | `dsg/` (`gen_questions.py`, `views_txt.py`, `answer.py` DeepSeek, `gemini.py`); category-neutral variant `dsg/neutral/` |
| Final test (sealed fresh_test_200) | `results/final_test/` (Stable@1), `results/final_test_dsg/` (DSG + CLIP, `stats.py`) |
| Held-out categories (fresh_cat) | `harvest2/ft_run2.sh` (generation, `SETS=fresh_cat`), `results/fresh_cat/` (Stable@1, `code/report.py`), `results/fresh_cat_dsg/` (DSG v1 / v2_neutral + CLIP) |
| Main table (Stable@1 + CLIP + DSG) | `results/final_measurements/make_final_table.py` -> `final_table.md`; DSG split by stability: `dsg_by_stability.py` |
| Transfer to other categories (devcat), multi-category pairs (M1/M2) | `harvest2/harvest_cat.sh`, `harvest2/mc_build.py`, `harvest2/mc_fix.py`; results `results/devcat_dec2/` |
| With rollback on (RQ5) | `harvest2/rq5_job.sh`, `rq5_caps.py`, `rq5_cmp.py` |
| Competing variants (negative results) | `experiments/` (see [experiments/README.md](experiments/README.md)) |
| Replication of BrickGPT (midway, App. Replication details) | generation: `src/brickrl/run_baseline.py`, `notebooks/`; evaluation, bootstrap and tables: `team_eval/midway/` (Elwin) |

## Setup

Python 3.11, [uv](https://docs.astral.sh/uv/), a CUDA GPU (we used AWS g5.2xlarge, 1x A10G 24 GB) and a Gurobi
license (free WLS Academic). Details: [SETUP.md](SETUP.md).

```bash
uv sync                                   # installs brickrl + pinned BrickGPT commit, TRL, PEFT
export GRB_LICENSE_FILE=~/gurobi.lic
uv run python -m brickrl.smoke_test       # 1 build + 1 Gurobi check
uv run pytest tests                       # CPU unit tests (no GPU, no Gurobi)
```

`AvaLovelace/BrickGPT` is a LoRA adapter on `meta-llama/Llama-3.2-1B-Instruct` (gated). Without Llama access,
`scripts/make_merged.py` builds the same model from an ungated copy of the base weights.

## Reproducing the main numbers

The job scripts are the files we ran. They assume the box layout (`~/brickgpt-project`, `runs/`, `data/`) and a
few data files that are not in the repo (`data/eval_dataset.json` = BrickGPT's 250 eval prompts;
`runs/final/data/eval_tablechair.json` = the 131 chair/table prompts, dev131). The steps:

1. **Harvest** (about 13 h on the GPU box): `bash runs/harvest_tc/scripts/driver.sh` runs
   `python -m brickrl.rollback_logger` with rollback on (tol 1e-6, up to 5 regenerations) on training captions
   (`brickrl.select_captions`), logging every attempt.
2. **Pairs**: `bash runs/gates_pilot/scripts/d_build_pairs.sh`, then `python runs/final/scripts/prep_final.py`
   -> prefix, local-m5 and shuffled-label pair files. DPO-36/72 and LD-DPO-36/72 all train on the same 284
   chair/table prefix pairs.
3. **Train**: DPO, `final_train.sh` (LoRA r 32 on q/v, lr 2e-4, beta 0.1, batch 4 x 4, max length 6144; 2 epochs =
   36 steps, 4 epochs = 72 steps). LD-DPO-72 (main model):
   ```bash
   bash harvest2/ld_job.sh ld_prefix_72 4 <prefix_pairs.jsonl> 0     # 4 epochs x 18 steps = 72 steps
   ```
   This trains, merges the LoRA (`runs/gates34/scripts/merge_lora.py`) and runs the dev131 evaluation.
4. **Evaluate**: `bash harvest2/dev131_eval.sh <name> <merged_model_dir> all` samples one build per dev131 prompt
   (seed 42, rollback off), labels it with Gurobi at tol 0 and 1e-6 (`brickrl.classify_failures`) and computes
   density/drift. devcat: `harvest2/devcat_eval.sh`.
5. **Fidelity**: CLIPScore via `clip_eval/render_all.py` + `clip_eval/metrics.py` (needs Blender/bpy, see
   `clip_eval/README.md`); DSG via `dsg/` (needs `DEEPSEEK_API_KEY` / `GEMINI_API_KEY`, see `dsg/README.md`).
6. **Table**: `python results/final_measurements/make_final_table.py` (numpy only) rebuilds the main table from the
   per-model files in that folder. This step runs offline from the repo as is.

All results are single-seed (seed 0 for training, seed 42 for sampling).

## Third-party code (used unmodified)

- **BrickGPT** (Pun et al., 2025), pinned commit `9c53c7c` in `pyproject.toml`: model, brick format, logit masking,
  rejection sampling, rollback, stability analysis. Our `LoggingBrickGPT` subclasses it to log attempts; it does
  not change its sampling. `clip_eval/metrics.py` is BrickGPT-experiments' official CLIPScore code.
- **TRL** (`DPOTrainer`, `DPOConfig` incl. `ld_alpha`), **PEFT** (LoRA), **Transformers**, **Datasets**.
- **Gurobi** (`gurobipy`) for the physics solve, through BrickGPT's stability analysis.

## AI use

Most of the code in this repository was written by an AI assistant (Claude, Anthropic) at the team's direction:
each file says so in its header, and [AI_USE_LOG.md](AI_USE_LOG.md) records what was generated and when. Team
members chose the experiments, set the specs, and checked the code and results (unit tests in `tests/`, the
equivalence test in `fast_sampler/equiv_bench.py`, the logger acceptance test in `scripts/logger_acceptance.py`,
and spot checks of builds and labels). The report's "AI use" section gives the details per member.

## Notes for the grader

- `src/brickrl/train_dpo.py` is the version cited in the report. The copy that ran on the GPU box from Dec 1 on is
  `experiments/as_run/train_dpo_east_A_d6776365.py`: it adds two optional flags (`--eval_pairs`,
  `--precompute_ref_log_probs`), and its first 100 lines are identical. With the flags off it trains the same way.
- `harvest2/dev131_eval.sh` is the evaluation script used for the reported dev131 runs (named `dev131_eval_orig.sh`
  on the box, where a queue wrapper called it).
- Earlier exploratory work (best-of-N judging data, FVB working notes, an LLM-repair pilot, controller state files)
  was removed in the cleanup and is still in the git history before this commit.
