# Stable AND on-prompt (results_gt_ep2_ep4, results_sft, results_sftsup)

on-prompt = CLIP >= GT p10 = 0.3068 (GT p5 0.3020, p25 0.3201; n_GT = 131). No score = not on-prompt.

| model | n | no score | Stable@1 tol 0 | on-prompt | **stable AND on-prompt** | on-prompt among stable | S∧O @p5 | S∧O @p25 | mean CLIP | mean DINO vs GT |
|---|---|---|---|---|---|---|---|---|---|---|
| prefix | 131 | 0 | 0.443 [0.361, 0.528] | 0.817 [0.742, 0.874] | **0.405 [0.324, 0.490]** | 0.914 (53/58) | 0.405 | 0.336 | 0.3270 | 0.8873 |
| prefix_ep4 | 131 | 0 | 0.618 [0.533, 0.697] | 0.740 [0.659, 0.808] | **0.489 [0.405, 0.573]** | 0.790 (64/81) | 0.511 | 0.397 | 0.3244 | 0.8834 |
| sft | 131 | 0 | 0.137 [0.089, 0.207] | 0.740 [0.659, 0.808] | **0.084 [0.048, 0.144]** | 0.611 (11/18) | 0.084 | 0.061 | 0.3221 | 0.8783 |
| sftsup_prefix_ep4 | 131 | 0 | 0.542 [0.457, 0.625] | 0.595 [0.510, 0.676] | **0.397 [0.317, 0.483]** | 0.732 (52/71) | 0.435 | 0.313 | 0.3159 | 0.8773 |

| comparison (same captions) | stable AND on-prompt (+/−, p) | on-prompt (+/−, p) | Stable@1 (+/−, p) |
|---|---|---|---|
| prefix vs prefix_ep4 | +16/−27, p=0.126 | +21/−11, p=0.11 | +11/−34, p=0.000824 |
| sft vs prefix_ep4 | +5/−58, p=1.66e-12 | +20/−20, p=1 | +4/−67, p=8.74e-16 |
| sftsup_prefix_ep4 vs prefix_ep4 | +23/−35, p=0.148 | +15/−34, p=0.0094 | +24/−34, p=0.237 |
