# EC2 runbook: from "instance is up" to a Stable@1 number

Written 2026-11-27 after a full code review (AI-generated plan, see AI_USE_LOG.md). Every stage ends in a
**gate**: a concrete output you look at before spending more money. If a gate fails, stop the instance and fix
locally; don't debug on a running GPU unless the fix is a one-liner.

Prices: g5.2xlarge on-demand ≈ $1.21/h (us-east-1, check console). All times below are **estimates from our T4
runs** (RS-only 29 s/build median, RS+RB 137 s/build median, n=24) until Gate 3 replaces them with A10G numbers.

---

## Code review: what would have broken or wasted GPU time

| # | Severity | Finding | Status |
|---|---|---|---|
| 1 | **blocker** | `uv sync` fails: hatchling refuses the `brickgpt @ git+...` dependency without `[tool.hatch.metadata] allow-direct-references = true`. `setup_g5.sh` dies in minute 3. | fixed in `proposed_fixes/` |
| 2 | **blocker** | `uv.lock` pins **transformers 5.23**. v5 `apply_chat_template(return_tensors='pt')` returns a BatchEncoding, which crashes `brickgpt/models/llm.py` (we hit this on Kaggle Nov 20). | pinned `<5` → 4.57.6 |
| 3 | **blocker** | Locked `pyarrow 26` refuses numpy 1.x, but brickgpt pins `numpy<2` (only for `bpy`) → `import datasets` fails → `train_dpo`, `select_captions`, `make_synthetic_pairs` crash. | `override-dependencies = ["numpy>=2"]` (we never import bpy; rendering stays in Elwin's env) |
| 4 | **blocker (team)** | `rollback_logger.py` and `build_pairs.py` are still skeletons (`NotImplementedError`), on the Mac, here and in the team repo. No real prefix/local pairs exist without them. | team writes (hints in §Stage 0) |
| 5 | money | `run_baseline.py` runs one process. Decoding is token-by-token Python, the A10G sits mostly idle; 3 processes ≈ 2.5–3× throughput for the same $/h. | added `--shard/--num_shards` |
| 6 | money | `sample_sequences.py` calls Gurobi twice per build (`stability_scores()` then `is_stable()` re-solves). | one solve |
| 7 | gap | `sample_sequences.py` has no `--model`, so RFT round 2 / sampling from a DPO model is impossible. | added `--model` |
| 8 | gap | Elwin's eval only finds `runs/{setting}_{prompts}_s{seed}/` (no model in the name). DPO evals must live at `runs/<model>/rs_first50_s42/`; `per_sample_eval --run <dir>` works on that, but `aggregate.py` globs `runs/*/per_sample.jsonl` only. | **ask Elwin** to glob `runs/*/*/` for Table 2 |
| 9 | heads-up | torch 2.15 wheels are CUDA 13.2 → need NVIDIA driver ≥ 580. Check `nvidia-smi` on the AMI (Stage 1). | check |
| 10 | heads-up | Gurobi's pip license can't solve even a 2-brick build (the model spans the 20³ grid). Anything that calls `is_stable()` (incl. future `tests/test_pairs.py`) needs the WLS `gurobi.lic`. | design tests around it |
| 11 | heads-up | TRL truncates at `max_length=4096` with `keep_start`, i.e. it silently cuts the END of a long completion (and its EOS). Fine for local pairs; count long seq/prefix pairs in `build_pairs`. | team decides |
| 12 | minor | `select_captions --n N` gives `floor(N/21)*21` rows (`--n 100` → 84). | know it |

| 13 | info (from the latest Kaggle notebook, 2026-11-27) | `AvaLovelace/BrickGPT` **is a LoRA adapter** on gated meta-llama (the notebook's `PeftModel.from_pretrained` works). Without approved Llama access, every script must use a locally merged model: `scripts/make_merged.py` (ported from the notebook) + `--model ~/brickgpt_merged`. Notebook pins (`transformers>=4.56.2,<5`, `trl==1.18.2`) match the new lock (4.57.6 / 1.18.2). | added `make_merged.py`, `smoke_test --model` |
| 14 | info | The notebook's `%%writefile train_dpo.py` cell has the OLD `pick_precision` (bf16 if `is_bf16_supported()`, else fp16) — on T4 that hits the sm80 error we fixed on Nov 20. The project file is the fixed one; on A10G both pick bf16, so EC2 is unaffected. Re-paste `src/brickrl/train_dpo.py` into that cell before any future T4 rerun. | note only |

Verified OK: brickgpt @9c53c7c vs Elwin's @59cca62 differ only in logging; train-time prompt tokens are
**identical** to BrickGPT's inference prompt with and without a prefix (`cpu_dryrun.py` step 4; note the chat
template trims the prefix's last `\n`, at train and inference alike); all 3 pair formats train, merge, and reload
into BrickGPT.

---

## Stage 0: local, before launching ($0)

1. **Apply `proposed_fixes/`** (pyproject + uv.lock + 2 scripts + `scripts/cpu_dryrun.py`), then on the Mac:
   ```bash
   uv sync && uv run python scripts/cpu_dryrun.py          # ~1 min, tiny random model, no GPU
   GRB_LICENSE_FILE=~/gurobi.lic uv run python scripts/cpu_dryrun.py   # step 2 must PASS (not SKIP)
   ```
   **Gate 0a:** `ALL PASSED` and step 2 = PASS (proves your WLS license works off-campus).
2. **Access checks** (each one has blocked us before):
   `huggingface-cli whoami` + open meta-llama/Llama-3.2-1B-Instruct page shows "access granted";
   AWS Service Quotas "Running On-Demand G and VT instances" ≥ 8; `AWS_SAFETY.md` A+B+C done.
3. **Captions** (needs HF, do it on the Mac):
   `uv run python -m brickrl.select_captions --n 60 --out data/captions_pilot.jsonl --seed 0`
   (gives 42 = 2/category) and `--n 1100 --seed 1` for the big run (1092). Check no overlap with the 250 eval prompts (script excludes test objects).
4. **Team-written code (Megha + Ivan)**. Hints only; write, test, log in AI_USE_LOG:
   - *rollback_logger.py*: subclass, copy `__call__`. At each failed attempt: `P = self._remove_all_bricks_after_first_unstable_brick(bricks)` (it loops, so P can be shorter than "before the first flagged brick"), `y_l = bricks.bricks[len(P):]`. Store `P.to_txt()` — that exact string is what inference sees (dry-run step 4).
   - Don't add Gurobi solves for logging (they are the cost). Upstream already solves the same structure twice (`_is_stable` in `__call__`, then again in the first loop of `_remove_all...`); a cache on `_stability_scores` keyed by `to_txt()` gets you the stress map for free.
   - **Acceptance test** (SPEC §6.8): same seed, 3 captions, `LoggingBrickGPT` final bricks == `BrickGPT` final bricks, byte-identical. Anything consuming torch RNG breaks this.
   - y_w exists only if final is stable AND `final[:len(P)] == P` (a later rollback can cut into P). Keep the row anyway, flagged, for yield stats.
   - Give it a `--model` flag (default `AvaLovelace/BrickGPT`) so it can use `~/brickgpt_merged`.
   - Consider capping `max_regenerations` (e.g. 20) for collection: the RS+RB time tail is long (137 ± 91 s median on T4). Research decision, write it down.
   - *build_pairs.py*: reuse Elwin's tested `midway/shapes.py: voxel_iou` instead of re-implementing. Drop pairs with empty y_w or y_l, `chosen_txt == rejected_txt`, or > ~3500 tokens. local: both `*_eos=False`; prefix/seq: both True.
   - *tests*: build_pairs tests can run without Gurobi if they read stress/stable flags from a fake log row.
   **Gate 0b:** logger acceptance test written; `pytest` green on the Mac (with WLS).
5. `git push` (or zip) the project so EC2 can `git clone` it. Never copy `gurobi.lic` into the repo.

---

## Stage 1: launch + setup (~40 min, ~$1)

```bash
scp -i key.pem ~/gurobi.lic ubuntu@<ip>:~/
ssh -i key.pem ubuntu@<ip>
git clone <repo> brickgpt-project && cd brickgpt-project
HF_TOKEN=hf_xxx bash scripts/setup_g5.sh
sudo bash scripts/auto_shutdown.sh install                 # AWS_SAFETY.md
nvidia-smi | head -4                                       # Driver Version must be >= 580 (finding 9)
tmux new -s run
# Llama access approved? `uv run huggingface-cli whoami` + try loading AvaLovelace/BrickGPT. If NOT approved:
uv run python scripts/make_merged.py --out ~/brickgpt_merged && export M=~/brickgpt_merged   # else: export M=AvaLovelace/BrickGPT
# from here on, pass --model $M to smoke_test, sample_sequences, run_baseline, train_dpo (and your rollback_logger)
uv run python scripts/cpu_dryrun.py                        # same dry run, now on the instance (~1 min)
uv run python -m brickrl.smoke_test --model $M            # real BrickGPT, 1 build RB off + 1 build RB on
```
**Gate 1:** `cuda True`, WLS banner (not "Restricted license"), dry run ALL PASSED, smoke test prints two lines
with `device=cuda`, and the RB-on build says `stable=True`. Write both seconds down.

## Stage 2: pilot data, 42 captions (~45 min, ~$1)

```bash
echo "Threads 2" > gurobi.env      # 3 processes x 2 Gurobi threads on 8 vCPU (Gurobi reads gurobi.env from cwd)
for i in 0 1 2; do
  uv run python -m brickrl.rollback_logger --captions data/captions_pilot.jsonl --out data/rollbacks_pilot.jsonl \
     --shard $i --num_shards 3 > logs/rb_pilot_$i.log 2>&1 &     # use your logger's actual CLI
done
for i in 0 1 2; do
  uv run python -m brickrl.sample_sequences --model $M --captions data/captions_pilot.jsonl --k 4 \
     --out data/seq_pilot_$i.jsonl --shard $i --num_shards 3 > logs/seq_pilot_$i.log 2>&1 &
done
watch -n 30 'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv; wc -l data/*pilot*.jsonl'
```
(6 processes share one GPU: ~5 GB each in fp32, fits 24 GB. If memory > 22 GB, run the two loops one after the other.)
Separate `--out` files per shard avoid two processes appending to one file.

**Gate 2:** from the logs compute: s/caption (RS+RB), s/build (RS only), rollbacks/caption, % captions with a
usable y_w, Stable@1 on train captions (`sample_sequences` prints it; ~0.2–0.3 expected).

## Stage 3: pairs + DPO smoke (~20 min, ~$0.5)

```bash
cat data/rollbacks_pilot*.jsonl > data/rollbacks_pilot_all.jsonl
uv run python -m brickrl.build_pairs --rollbacks data/rollbacks_pilot_all.jsonl --out data/pairs_local_m5_pilot.jsonl --variant local --m 5
uv run python -m brickrl.train_dpo --model $M --pairs data/pairs_local_m5_pilot.jsonl --out runs/smoke_local --max_steps 10 --no_merge
```
**Gate 3:** pair yield = pairs / caption (needed for the Stage 5 budget); 5 random pairs read by eye (P ends
where y_l starts, y_w looks like a plausible continuation); training: first logged loss ≈ 0.69, no OOM,
`nvidia-smi` peak < 22 GB. For seq/prefix pairs (longer) run the same smoke with `--bs 2 --grad_accum 8`.

Now **write the real numbers into this table** and compute Session 2's cost before continuing:

| quantity | T4 estimate | A10G measured |
|---|---|---|
| s/caption, RS+RB logging, per process | ~140 | |
| s/build, RS only, per process | ~30 | |
| usable pairs / caption | ~1–1.5 (paper: median 2 rollbacks) | |
| captions for 1k pairs | ~700–1000 | |

## Stage 4: first visible result, tonight (~1 h, ~$1.5)

Train on the pilot pairs (tiny, NOT a reportable result, just proves the loop closes), then Stable@1 on the first
50 eval prompts for the base model and the DPO model, same seed, same GPU:
```bash
uv run python -m brickrl.train_dpo --model $M --pairs data/pairs_local_m5_pilot.jsonl --out runs/dpo_local_m5_pilot --epochs 1
for MM in $M runs/dpo_local_m5_pilot/merged; do
  N=$( [ "$MM" = "$M" ] && echo brickgpt || echo dpo_local_m5_pilot )
  for i in 0 1 2; do uv run python -m brickrl.run_baseline --setting rs --model $MM --limit 50 \
      --out runs/$N/rs_first50_s42 --shard $i --num_shards 3 & done; wait
done
uv run python - <<'EOF'          # quick sanity numbers; official ones come from Elwin's per_sample_eval
import json, glob, statistics as st
from brickgpt.data import BrickStructure
for d in ["runs/brickgpt/rs_first50_s42", "runs/dpo_local_m5_pilot/rs_first50_s42"]:
    rows = [json.load(open(f)) for f in glob.glob(d + "/generations/*.json")]
    s = [BrickStructure.from_txt(r["output"]).is_stable() for r in rows]
    n = [len(r["output"].strip().splitlines()) for r in rows]
    print(f"{d}: n={len(rows)} Stable@1={sum(s)/len(s):.3f} mean_bricks={st.mean(n):.1f}")
EOF
```
**Gate 4 = the thing you can look at:** two lines, base vs DPO-pilot Stable@1 and mean bricks on 50 prompts
(base should land near 23% ± ~12 at n=50). The DPO number will be noisy; the point is that the whole loop
(log → pairs → train → merge → generate → score) ran on real data. Then `tar czf pilot.tgz data/*pilot* runs logs`, copy it back, **stop the instance**.

## Stage 5: overnight collection (Session 2, ~6–10 h, ~$8–15, numbers from Gate 3)

```bash
bash scripts/run_then_stop.sh bash -c '
  for i in 0 1 2; do uv run python -m brickrl.rollback_logger --captions data/captions_1100.jsonl \
      --out data/rollbacks_$i.jsonl --shard $i --num_shards 3 & done; wait'
```
Resumable (one row per caption, `done_keys`), so a spot reclaim or crash loses ≤ 1 caption per shard.
Sequence samples for DPO-seq/RFT (K=4, ~500 captions) go in the same night if Gate 3 says they fit.
**Gate 5:** ≥ 1,000 usable pairs after the IoU filter; per-category counts not dominated by 2–3 categories.

## Stage 6: the comparison (Session 3, ~$2 per model)

Per model: train (500 or 1k pairs) → merge → `run_baseline --setting rs` on all 250 prompts with 3 shards
(~45 min) → hand `runs/<model>/rs_full250_s42` to Elwin → Table 2 row. Order by value: **DPO-local m=5 @1k**
first (the main claim vs 23.2%), then DPO-prefix (BrickDPO's method, brick-count check), DPO-seq, RFT, then
m ∈ {1, 20} and the no-IoU-filter ablation.

## Budget summary (estimates; replace after Gate 3)

| Stage | Wall time | Cost |
|---|---|---|
| 1–4 (first session) | ~3 h | ~$4 |
| 5 (overnight collection) | 6–10 h | $8–15 |
| 6 (~8 models × train + 250-prompt eval) | ~12 h | ~$15–20 |
| **Total** | | **~$30–40 of $300** |

Biggest risk to this estimate is RS+RB seconds per caption on the A10G. Gate 3 measures it.
