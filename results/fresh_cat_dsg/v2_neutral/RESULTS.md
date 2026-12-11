# fresh_cat DSG results
Protocol: PROTOCOL.md. stable&faithful = stable@0 and DSG>=0.8. McNemar b/c = model-only / SFT-only.

## Judge DS  (parse failures kept as scored: 0)

| model | DSG mean [95% CI] | diff vs SFT | sign-flip p | Stable@1 tol0 | stable&faithful [CI] | McNemar vs SFT (b/c, p) |
|---|---|---|---|---|---|---|
| SFT (BrickGPT) | 0.739 [0.673, 0.799] | – | – | 0.236 | 0.197 [0.126, 0.268] | – |
| LD-DPO-72 | 0.733 [0.669, 0.795] | -0.005 | 0.88 | 0.417 | 0.276 [0.197, 0.354] | 23/13, p=0.13 |
| GT bricks | 0.915 [0.876, 0.948] | +0.176 | 1e-05 | – | – | – |
LD-72-stable prompts (n=53): SFT 0.731 vs LD-72 0.785 (diff +0.055, sign-flip p=0.21)
LD-72-unstable prompts (n=74): SFT 0.745 vs LD-72 0.696 (diff -0.048, sign-flip p=0.38)
Both-stable prompts (n=17): SFT 0.871 vs LD-72 0.870 (sign-flip p=1)

## Judge Gem  (parse failures kept as scored: 0)

| model | DSG mean [95% CI] | diff vs SFT | sign-flip p | Stable@1 tol0 | stable&faithful [CI] | McNemar vs SFT (b/c, p) |
|---|---|---|---|---|---|---|
| SFT (BrickGPT) | 0.471 [0.396, 0.542] | – | – | 0.236 | 0.126 [0.071, 0.189] | – |
| LD-DPO-72 | 0.473 [0.398, 0.548] | +0.002 | 0.96 | 0.417 | 0.165 [0.102, 0.228] | 16/11, p=0.44 |
| GT bricks | 0.744 [0.679, 0.806] | +0.273 | 1e-05 | – | – | – |
LD-72-stable prompts (n=53): SFT 0.535 vs LD-72 0.481 (diff -0.054, sign-flip p=0.4)
LD-72-unstable prompts (n=74): SFT 0.425 vs LD-72 0.467 (diff +0.042, sign-flip p=0.4)
Both-stable prompts (n=17): SFT 0.651 vs LD-72 0.458 (sign-flip p=0.2)
