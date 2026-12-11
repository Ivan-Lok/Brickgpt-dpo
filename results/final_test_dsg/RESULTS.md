# Final test (fresh_test_200) DSG results
Protocol: PROTOCOL.md (DSG). CLIP section at the end. stable&faithful = stable@0 and DSG>=0.8. McNemar b/c = model-only / SFT-only.

## Judge DS  (parse failures kept as scored: 0)

| model | DSG mean [95% CI] | diff vs SFT | sign-flip p | Stable@1 tol0 | stable&faithful [CI] | McNemar vs SFT (b/c, p) |
|---|---|---|---|---|---|---|
| SFT (BrickGPT) | 0.800 [0.754, 0.842] | – | – | 0.090 | 0.070 [0.035, 0.105] | – |
| DPO ep2 | 0.819 [0.775, 0.858] | +0.019 | 0.46 | 0.365 | 0.285 [0.225, 0.350] | 52/9, p=1.8e-08 |
| DPO-72 (ep4) | 0.808 [0.765, 0.849] | +0.008 | 0.75 | 0.550 | 0.465 [0.395, 0.535] | 84/5, p=1.4e-19 |
| LD-DPO-72 | 0.716 [0.663, 0.768] | -0.084 | 0.0069 | 0.750 | 0.520 [0.450, 0.590] | 95/5, p=1.3e-22 |
| GT bricks | 0.925 [0.898, 0.949] | +0.126 | 1e-05 | – | – | – |

LD-72 vs DPO-72: DSG diff -0.092 (sign-flip p=0.00034); stable&faithful McNemar 39/28, p=0.22
LD-72-stable prompts (n=150): SFT 0.823 vs LD-72 0.772 (diff -0.051, sign-flip p=0.14)
LD-72-unstable prompts (n=50): SFT 0.732 vs LD-72 0.549 (diff -0.182, sign-flip p=0.01)
Both-stable prompts (n=14): SFT 0.909 vs LD-72 0.780 (sign-flip p=0.22)
table (n=122): sft 0.743, ep2 0.773, ep4 0.758, ld72 0.622, gt 0.929
chair (n=78): sft 0.889, ep2 0.890, ep4 0.888, ld72 0.864, gt 0.919

## Judge Gem  (parse failures kept as scored: 0)

| model | DSG mean [95% CI] | diff vs SFT | sign-flip p | Stable@1 tol0 | stable&faithful [CI] | McNemar vs SFT (b/c, p) |
|---|---|---|---|---|---|---|
| SFT (BrickGPT) | 0.704 [0.654, 0.753] | – | – | 0.090 | 0.055 [0.025, 0.090] | – |
| DPO ep2 | 0.708 [0.654, 0.759] | +0.004 | 0.89 | 0.365 | 0.250 [0.190, 0.310] | 45/6, p=1.8e-08 |
| DPO-72 (ep4) | 0.683 [0.630, 0.734] | -0.021 | 0.47 | 0.550 | 0.375 [0.310, 0.440] | 68/4, p=4.6e-16 |
| LD-DPO-72 | 0.646 [0.591, 0.700] | -0.057 | 0.058 | 0.750 | 0.450 [0.380, 0.520] | 82/3, p=5.3e-21 |
| GT bricks | 0.871 [0.840, 0.900] | +0.167 | 1e-05 | – | – | – |

LD-72 vs DPO-72: DSG diff -0.037 (sign-flip p=0.14); stable&faithful McNemar 37/22, p=0.067
LD-72-stable prompts (n=150): SFT 0.737 vs LD-72 0.710 (diff -0.027, sign-flip p=0.4)
LD-72-unstable prompts (n=50): SFT 0.603 vs LD-72 0.454 (diff -0.149, sign-flip p=0.051)
Both-stable prompts (n=14): SFT 0.726 vs LD-72 0.711 (sign-flip p=0.87)
table (n=122): sft 0.646, ep2 0.674, ep4 0.612, ld72 0.541, gt 0.873
chair (n=78): sft 0.793, ep2 0.761, ep4 0.793, ld72 0.811, gt 0.867

## CLIP (official definition, same as dev131: Cycles 64 spp + OIDN, openai ViT-B/32, "A LEGO model of: <caption>", CPU fp32)
Renders 2026-12-11 00:00–00:15Z (East: LD-72, DPO-72; West: SFT, GT), metrics.py on East. Raw + per-build in clip/. 1 collision build excluded for ep4 and ld72.
| model | CLIP [95% CI] | diff vs SFT [paired CI] | DINOv2 vs GT |
|---|---|---|---|
| GT | .3357 [.3329, .3386] | – | – |
| SFT | .3213 [.3178, .3248] | – | .8730 |
| DPO-72 (ep4) | .3248 [.3210, .3284] | +.0033 [−.0007, .0072] | .8789 |
| LD-DPO-72 | .3242 [.3207, .3277] | +.0028 [−.0012, .0068] | .8829 |
