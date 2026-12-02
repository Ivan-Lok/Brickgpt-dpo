# Poster kit (Dec 2, 2026) — LD-72 = main model

Everything Megha / Elwin need to build the poster, in one place. Single seed, one sample per caption, rollback OFF. dev131 and devcat are DEV sets (the sealed fresh test is not in this repo).

## Headline numbers (Stable@1, Gurobi tol 0 / 1e-6)

| set | SFT | ep4 (plain DPO, 72 steps) | **LD-72 (LD-DPO, 72 steps)** |
|---|---|---|---|
| dev131 (chair+table, n=131) | .137 / .160 | .618 / .626 | **.702 / .756** |
| devcat (19 unseen categories, n=201) | .209 / .269 | not run | **.398 / .612** |

Caveat for the poster: LD-72 is denser than GT (dev131 dense .359, fill .399 vs GT .320). Fill-controlled gain on devcat is still +13.1pp (tol0, p=.008) / +25.6pp (1e-6). See `poster/T2_fill_controlled.md`.

## Files

| what | path |
|---|---|
| **Method figure (LD-DPO, big text)** | `poster/method_fig/method_ld_dpo.png` (also `.pdf`, `.svg`; source `make_method_fig.py`) |
| Headline table, all arms | `poster/T1_headline.md` / `.csv` |
| Fill / size-controlled table | `poster/T2_fill_controlled.md` |
| Per-category bar chart (devcat) | `poster/F1_devcat_per_category_tol{0,1e-06}.png` |
| Stable vs dense scatter | `poster/F2_stable_vs_dense.png` |
| Random samples, 10 categories (GT/SFT/LD-72/M2-72) | `poster/F3_sample_sheet_devcat_{a,b}.png` |
| DPO reward curves | `poster/F4_rewards_vs_steps.png` |
| **Per-prompt results, LD-72 (dev131 + devcat)** | `results/per_prompt/per_prompt_ld72.csv` |
| Per-prompt results, all models | `results/per_prompt/per_prompt_all_models.csv` |
| **failures.json, LD-72 dev131** | `results/dev131_dec2/ld72/failures.json` (+ `generated_dataset.json` = raw builds) |
| failures.json, LD-72 devcat | `results/devcat_dec2/ld72/failures.json` |
| failures.json, other arms | `results/dev131_dec2/{sft,ep2,ep4,ld36}/`, `results/devcat_dec2/{sft,ld36,m1,m2,m2_72}/` |
| Pictures of all 19 devcat categories | `docs/img/devcat/cmp_devcat_1…5_*.jpg` (GT/SFT/LD-72/M2-72/M2, first 2 objects per category, not cherry-picked) |
| Success examples (SFT unstable → LD-72 stable) | `docs/img/devcat/success_devcat_{1,2}.jpg`, `success_dev131_chair_table.jpg` |
| Failure-case pictures | `docs/img/devcat/devcat_fail_{tall,vehicles,vessels_bed}.jpg`, `devcat_flat_*.jpg`, `docs/img/figB_failures_blocky.jpg` |

## failures.json format
`summary` = rates per subset (`all`, size buckets); `builds` = one entry per caption:
`object_id, category_id, n_bricks, gt_bricks, floating, floating_bricks, empty, stable@0, stable@1e-06, type@0, type@1e-06` (type ∈ stable / floating / physics / empty).
Category names for devcat object_ids: `category` column in the per-prompt CSV.

## per_prompt CSV columns
`set, model, object_id, category, caption, stable_tol0, stable_tol1e-6, dense (fill > GT fill + .1), floating, n_bricks, gt_n_bricks, height, gt_height, fill, gt_fill`.
Rebuild: `python3 results/per_prompt/make_per_prompt.py poster/code <poster data dir>`.

New today: M2-72 (754 union pairs, 72 steps) devcat Gurobi labels: .418 / .642, ties LD-72 (McNemar p=.73 / .52) but denser (dense .53 vs .42). LD-72 stays main.
