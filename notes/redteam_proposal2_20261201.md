# Red team on Fable Proposal 2 (FVB joint), 2026-12-01 02:30 ET
Verdict: AGREE scope with 6 required changes. Realistic odds of passing the full success gate ~15-25%; start the fallback (existing prefix-DPO) poster in parallel.

Strongest objection: the "smaller" shortcut returns via phys pairs. In harvest2, stable builds have far fewer bricks than unstable (n_ratio .69 vs .86; within caption -11.6 bricks). So in FVB-phys pairs chosen is usually shorter; DPO learns length (what bonA learned).

Required:
1. Length control: log dBricks/dTokens per pair; keep phys pairs only if chosen/rejected bricks in 0.8-1.25. Log mean n_ratio + truncation rate in train/eval. Arm FAILS if dev n_ratio drops >10% relative to ep2, even if Stable@1 rises.
2. V_phys via Gurobi first-unstable brick index (same as upstream rollback = proven prefix-DPO signal, consistent with tol0 label), not connectivity scan (floating = subset). Connectivity OK as fast prefilter.
3. 0-GPU yield check before pilot: per-sample pass rate of the full joint chosen definition on harvested eos samples. Batch 1: stable+DSG>=.8 only 30%, P25-P75 excludes half of GT, so expect ~10-15%. If <12%, loosen chosen proportion band to P10-P90 (rejected band unchanged). Else 40% cut gate fails predictably.
4. Pair-type mix: tag phys / shape / DSG-only. DSG-only (both stable) <= 1/3 (whole-suffix bonA-style, memorised before). Held-out acc per type.
5. Success gate adds non-inferiority vs ep2: solid-box rate, fill>GT+.1 rate, truncation rate not higher. Ivan blind labels = third fidelity check if done by Wed.
6. Judge split: DeepSeek filter only, Gemini eval only; never tune thresholds on Gemini. kappa .65 = correlated; poster says "partially independent".

Agree as proposed: rules-only cut localisation, mid-leg shape cuts, chairs phys-only, original suffix as a sibling, from ep2 rpo 1.0, matched steps, three arms. FVB-phys-only is the key ablation.

Cheaper / better odds: main arm = FVB-phys + fidelity floor on chosen only (DSG>=.8, proportion P10-P90), no DSG-rejected pairs. Higher yield, clean credit (first token after cut separates). DSG/shape pairs as a 2nd arm only if yield allows; if time is short, run this first.

Novelty (secondary): closest = Step-DPO first-error branching; BrickDPO F25 already did rollback->DPO. New = on-policy branching on thousands of unseen captions + joint physics/fidelity verifier + fidelity floor against the shortcut. Cite Rollback-Free, PVPO, Step-DPO; no "first".
