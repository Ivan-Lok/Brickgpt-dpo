# BrickGPT rollback distillation — Ivan's part (feedback + training)

Scaffold created 2026-11-20 for the midway report. Owner: Ivan (sampling, solver labels, pairs, RFT/DPO; RQ2–3).

**Final report numbers (CLIP, DSG, Stable@1):** [results/final_measurements/](results/final_measurements/README.md) · **Progress update & storyline:** [TEAM_UPDATE.md](TEAM_UPDATE.md) (Dec 1, 2026) · **Dec 2 multi-category update:** [UPDATE_DEC2_MULTICAT.md](UPDATE_DEC2_MULTICAT.md)

## Layout
```
SETUP.md                  env setup: uv, HF token, Gurobi WLS, AWS g5
AI_USE_LOG.md             running AI-use log for the midway disclosure (keep updating)
pyproject.toml            deps (brickgpt from GitHub, trl, peft, datasets)
scripts/setup_g5.sh       one-shot setup on a fresh g5.2xlarge (Deep Learning AMI)
AWS_SAFETY.md             budget alerts, billing alarm, auto-stop (read before first launch)
scripts/auto_shutdown.sh  stop instance after 30 min GPU+CPU idle (cron)
scripts/run_then_stop.sh  run a job, sync to S3, then stop the instance
src/brickrl/
  io_utils.py             jsonl helpers                         [AI boilerplate]
  select_captions.py      stratified training captions          [AI boilerplate]
  smoke_test.py           1 build + Gurobi check, timing         [AI boilerplate]
  sample_sequences.py     K builds/caption, RS on, RB off, S(B)  [AI boilerplate]
  rollback_logger.py      log every rollback (P, y_l, final)    [TEAM WRITES — skeleton + hints only]
  build_pairs.py          prefix/local pairs + IoU filter       [TEAM WRITES — skeleton + hints only]
  train_dpo.py            TRL DPO on LoRA from BrickGPT          [AI boilerplate]
tests/test_pairs.py       hand-built structures for pair logic  [TEAM WRITES]
data/                     captions, samples, rollback logs, pairs (gitignored)
```

## Order of work
1. `SETUP.md` → `python -m brickrl.smoke_test` (proves model + Gurobi work, gives seconds/build).
2. `python -m brickrl.select_captions --n 2000 --out data/captions_2000.jsonl` (pilot: `--n 100`).
3. `python -m brickrl.sample_sequences --captions data/captions_100.jsonl --k 4` → Stable@1 of π_SFT on train captions (sequence pairs for DPO-seq).
4. Write `rollback_logger.py` (team) → run on pilot captions → measure pair yield per caption.
5. Write `build_pairs.py` (team) → `data/pairs_local_m5.jsonl`.
6. `python -m brickrl.train_dpo --pairs data/pairs_local_m5.jsonl --out runs/dpo_local_m5_pilot` → hand to Megha/Elwin for eval.
