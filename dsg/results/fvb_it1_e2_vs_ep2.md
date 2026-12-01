# fvb_it1_e2 vs ep2 (dev131, paired; DSG variant both, same prompts/questions as stored arms)

| subset | judge | n | DSG ep2 | DSG fvb_it1_e2 | diff [95% bootstrap CI] | Q1 pass ep2 | Q1 pass new |
|---|---|---|---|---|---|---|---|
| all | DeepSeek | 131 | 0.763 | 0.706 | -0.058 [-0.126, +0.009] | 0.863 | 0.809 |
| all | Gemini | 131 | 0.688 | 0.609 | -0.079 [-0.143, -0.013] | 0.824 | 0.771 |
| chairs | DeepSeek | 51 | 0.900 | 0.829 | -0.071 [-0.140, -0.014] | 0.980 | 0.922 |
| chairs | Gemini | 51 | 0.868 | 0.768 | -0.100 [-0.180, -0.032] | 0.980 | 0.882 |
| tables | DeepSeek | 80 | 0.676 | 0.627 | -0.049 [-0.148, +0.053] | 0.787 | 0.738 |
| tables | Gemini | 80 | 0.573 | 0.508 | -0.065 [-0.160, +0.031] | 0.725 | 0.700 |

| subset | solid-box (dense flag) ep2 | new | solid80 (fill>=.8) ep2 | new | n |
|---|---|---|---|---|---|
| all | 0.244 | 0.580 | 0.015 | 0.061 | 131 |
| chairs | 0.294 | 0.647 | 0.000 | 0.000 | 51 |
| tables | 0.212 | 0.537 | 0.025 | 0.100 | 80 |

parse_ok: DS new 131/131, Gemini new 131/131. Gemini cumulative spend in dsg/results/gemini_spend_ledger.jsonl.