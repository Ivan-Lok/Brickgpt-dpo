# Final sealed test: fresh_test_200 (2026-12-10)

AI-generated (Claude), run on Ivan's go 2026-12-10 01:56Z. The test set was built 2026-12-01, sealed, and used exactly once here.

## Setup (pre-registered in notes/STATE.md, 2026-12-02)
- Prompts: `fresh_test_200.jsonl` (sha256 173e7834…), eval file `fresh_test_200_eval.json` (sha256 abae2508…). 200 captions, unused before this run.
- Decoding: rejection sampling on, rollback off, seed 42, 3 shards, each model sampled once. Stability labels: Gurobi, tol 0 and 1e-6 (`brickrl.classify_failures`).
- Sampler check: 30 fixed prompts, fast sampler vs upstream sampler, byte-identical for LD-72 (30/30) and SFT (30/30), so the fast sampler was used (`raw/verify_*`).
- Models (weights sha256 in `raw/<model>/meta.json`): SFT = BrickGPT (sha 5d07410f, same as devcat SFT); ep2 = prefix DPO 2 epochs; ep4 = prefix DPO 4 epochs ("DPO-72"); LD-72 = LD-DPO 72 steps (sha f86333a7, same as all earlier LD-72 runs). SFT and LD-72 were re-merged from the saved adapters because the instance-store disk is wiped on stop; the hashes match the earlier runs.
- M2-72 and fresh_cat were not run (out of scope for this report).

## Results
See `table.md` (also `summary.json`, `per_build.csv`). Metrics are the same as `results/final_measurements/score_builds.py`:
Stable@1 = Gurobi-stable and no floating component; dense = fill > GT fill + 0.1; S&ND = stable and not dense; floating = any ungrounded component.
Wilson 95% CI; exact two-sided McNemar on paired prompts; Holm over the 2 primary tests (LD-72 vs SFT, two tols). Other comparisons are secondary (unadjusted p).

## Files
- `make_final_test_table.py`, `score_builds.py` (copy, with a fallback for this eval format's `gt_bricks` field)
- `raw/<model>/generated_dataset.json`, `failures.json`, `meta.json`
- `scripts/ft_launch2.sh` (launcher used; calls the box's `harvest2/ft_run.sh` restricted to fresh_test_200)

Reproduce: `PYTHONPATH=src python results/final_test/make_final_test_table.py --prompts results/final_test/fresh_test_200_eval.json --out results/final_test sft=results/final_test/raw/sft ep2=results/final_test/raw/ep2 ep4=results/final_test/raw/ep4 ld72=results/final_test/raw/ld72`

## Headline (tol 0)
SFT .090 → ep2 .365 → ep4 .550 → LD-72 .750. LD-72 vs SFT 136/4 (p=2e-35); LD-72 vs ep4 57/17 (p=3e-6).
By category (Stable@1 tol 0): chair (03001627, n=78) SFT .115, ep2 .385, ep4 .692, LD-72 .872; table (04379243, n=122) SFT .074, ep2 .352, ep4 .459, LD-72 .672.
Caveat: dense rises with DPO (SFT .185, ep4 .365, LD-72 .370) and median height 15 → 18 (GT 12); S&ND still rises .070 → .480.
