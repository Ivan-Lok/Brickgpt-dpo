# stab_h2_it1_e2 vs ep2 (dev131, paired; DSG variant both, same prompts/questions as stored arms)

| subset | judge | n | DSG ep2 | DSG stab_h2_it1_e2 | diff [95% bootstrap CI] | Q1 pass ep2 | Q1 pass new |
|---|---|---|---|---|---|---|---|
| all | DeepSeek | 131 | 0.763 | 0.706 | -0.057 [-0.124, +0.010] | 0.863 | 0.817 |
| all | Gemini | 131 | 0.688 | 0.629 | -0.059 [-0.121, +0.006] | 0.824 | 0.786 |
| chairs | DeepSeek | 51 | 0.900 | 0.819 | -0.081 [-0.151, -0.020] | 0.980 | 0.902 |
| chairs | Gemini | 51 | 0.868 | 0.744 | -0.124 [-0.205, -0.052] | 0.980 | 0.863 |
| tables | DeepSeek | 80 | 0.676 | 0.634 | -0.041 [-0.137, +0.060] | 0.787 | 0.762 |
| tables | Gemini | 80 | 0.573 | 0.556 | -0.016 [-0.108, +0.073] | 0.725 | 0.738 |

| subset | solid-box (dense flag) ep2 | new | solid80 (fill>=.8) ep2 | new | n |
|---|---|---|---|---|---|
| all | 0.244 | 0.580 | 0.015 | 0.046 | 131 |
| chairs | 0.294 | 0.608 | 0.000 | 0.000 | 51 |
| tables | 0.212 | 0.562 | 0.025 | 0.075 | 80 |

# stab_h2_it1_e2 vs fvb_it1_e2 (paired)

| subset | judge | n | DSG fvb_it1_e2 | DSG stab_h2_it1_e2 | diff [95% CI] | Q1 fvb_it1_e2 | Q1 stab_h2_it1_e2 |
|---|---|---|---|---|---|---|---|
| all | DeepSeek | 131 | 0.706 | 0.706 | +0.001 [-0.044, +0.043] | 0.809 | 0.817 |
| all | Gemini | 131 | 0.609 | 0.629 | +0.020 [-0.021, +0.063] | 0.771 | 0.786 |
| chairs | DeepSeek | 51 | 0.829 | 0.819 | -0.010 [-0.074, +0.056] | 0.922 | 0.902 |
| chairs | Gemini | 51 | 0.768 | 0.744 | -0.024 [-0.077, +0.038] | 0.882 | 0.863 |
| tables | DeepSeek | 80 | 0.627 | 0.634 | +0.008 [-0.053, +0.065] | 0.738 | 0.762 |
| tables | Gemini | 80 | 0.508 | 0.556 | +0.049 [-0.007, +0.106] | 0.700 | 0.738 |

dense flag: fvb_it1_e2 0.580 vs stab_h2_it1_e2 0.580

parse_ok: DS new 131/131, Gemini new 131/131. Gemini cumulative spend in dsg/results/gemini_spend_ledger.jsonl.