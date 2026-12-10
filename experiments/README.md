# Variants reported as negative or side results

Code for the "Competing variants" the report compares against prefix-DPO / LD-DPO. None of these is part of the
main method. Files are kept as they ran on the GPU boxes (some read inputs by hard-coded box or S3 paths).

| Folder | Variant (report name) | Entry points |
|---|---|---|
| `bon/` | Best-of-N re-ranking: whole-build pairs from DPO-36's own samples, judged for stability + fidelity | `bon_sample.py` (sampling), `bon_pairs.py` / `bon_levels.py` (pairs), `bon_judge.py` (VLM judge), `bon_mix.py` (final mix), `bon_run.sh` |
| `fvb/` | FVB (first-violation branching), stab-h2 and fill-balanced FVB: continue DPO-36 on pairs cut at the first stability violation | `fvb_scan.py`, `fvb_full_cuts.py`, `build_train.py`, `train_fvb.sh`, `train_fvb_it2.sh`, `train_fill.sh` |
| `guard_sft/` | Guard variants: floating-brick guard during sampling, and SFT on guard feedback | `apply_strict.py`, `build_feedback_sft_v2.py`, `arm_fb2.sh`, `connectivity_guard_fb2.py` (guard as used for that arm) |
| `rft_and_drift/` | RFT on the model's own stable, non-dense builds | `rft_nd_v3_hi.sh` (training job), `rft3.py` (selection; needs `rft_pool.py`, not kept) |
| `as_run/` | Exact `train_dpo.py` used on the box from Dec 1 (sha256 `d6776365...`) | see the main README, "Notes for the grader" |

The multi-category variants (M1/M2) and the rollback-on evaluation (RQ5) are in `../harvest2/`, because they reuse the
main pipeline unchanged.
