# fresh_cat DSG results
Protocol: PROTOCOL.md. stable&faithful = stable@0 and DSG>=0.8. McNemar b/c = model-only / SFT-only.

## Judge DS  (parse failures kept as scored: 0)

| model | DSG mean [95% CI] | diff vs SFT | sign-flip p | Stable@1 tol0 | stable&faithful [CI] | McNemar vs SFT (b/c, p) |
|---|---|---|---|---|---|---|
| SFT (BrickGPT) | 0.413 [0.334, 0.493] | – | – | 0.236 | 0.134 [0.079, 0.197] | – |
| LD-DPO-72 | 0.413 [0.334, 0.496] | -0.000 | 1 | 0.417 | 0.189 [0.126, 0.260] | 14/7, p=0.19 |
| GT bricks | 0.710 [0.634, 0.784] | +0.297 | 1e-05 | – | – | – |
LD-72-stable prompts (n=53): SFT 0.443 vs LD-72 0.487 (diff +0.044, sign-flip p=0.49)
LD-72-unstable prompts (n=74): SFT 0.392 vs LD-72 0.360 (diff -0.031, sign-flip p=0.59)
Both-stable prompts (n=17): SFT 0.594 vs LD-72 0.582 (sign-flip p=1)

## Judge Gem  (parse failures kept as scored: 0)

| model | DSG mean [95% CI] | diff vs SFT | sign-flip p | Stable@1 tol0 | stable&faithful [CI] | McNemar vs SFT (b/c, p) |
|---|---|---|---|---|---|---|
| SFT (BrickGPT) | 0.424 [0.352, 0.496] | – | – | 0.236 | 0.118 [0.063, 0.173] | – |
| LD-DPO-72 | 0.429 [0.357, 0.501] | +0.004 | 0.91 | 0.417 | 0.134 [0.079, 0.197] | 11/9, p=0.82 |
| GT bricks | 0.742 [0.676, 0.807] | +0.318 | 1e-05 | – | – | – |
LD-72-stable prompts (n=53): SFT 0.447 vs LD-72 0.440 (diff -0.008, sign-flip p=0.9)
LD-72-unstable prompts (n=74): SFT 0.408 vs LD-72 0.421 (diff +0.013, sign-flip p=0.82)
Both-stable prompts (n=17): SFT 0.546 vs LD-72 0.533 (sign-flip p=0.94)
