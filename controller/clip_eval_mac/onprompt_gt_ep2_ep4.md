# Stable AND on-prompt (results_gt_ep2_ep4)

on-prompt = CLIP >= GT p10 = 0.3068 (GT p5 0.3020, p25 0.3201; n_GT = 131). No score = not on-prompt.

| model | n | no score | Stable@1 tol 0 | on-prompt | **stable AND on-prompt** | on-prompt among stable | S∧O @p5 | S∧O @p25 | mean CLIP | mean DINO vs GT |
|---|---|---|---|---|---|---|---|---|---|---|
| prefix | 131 | 0 | 0.443 [0.361, 0.528] | 0.817 [0.742, 0.874] | **0.405 [0.324, 0.490]** | 0.914 (53/58) | 0.405 | 0.336 | 0.3270 | 0.8873 |
| prefix_ep4 | 131 | 0 | 0.618 [0.533, 0.697] | 0.740 [0.659, 0.808] | **0.489 [0.405, 0.573]** | 0.790 (64/81) | 0.511 | 0.397 | 0.3244 | 0.8834 |

| comparison (same captions) | stable AND on-prompt (+/−, p) | on-prompt (+/−, p) | Stable@1 (+/−, p) |
|---|---|---|---|
| prefix_ep4 vs prefix | +27/−16, p=0.126 | +11/−21, p=0.11 | +34/−11, p=0.000824 |
