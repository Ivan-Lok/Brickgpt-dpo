# T1 Headline results (Stable@1, one sample per caption, seed 42, rollback OFF)

Stable@1 = Gurobi-stable build on the first sample, at force tolerance 0 and 1e-6. S&ND = stable AND not dense. dense = fill > GT fill + 0.1. float = has a brick component not connected to the ground. * = fast_fp32 sampler (same algorithm, report-only); others upstream sampler. β = DPO beta, α = LD-DPO ld_alpha. All DPO arms: LoRA r32 q/v on BrickGPT SFT, lr 2e-4, eff. batch 16, seed 0, single seed. **Not run**: M2-72 dev131. M1 dev131 not run, M2 dev131 stopped at 36/131. Fill these by putting failures.json into the M2-72 dirs and re-running code/make_poster.py.

### dev131 (n=131 captions; chair+table)

| model | loss | train pairs | steps | n | Stable@1 tol0 | Stable@1 tol1e-6 | S&ND tol0 | S&ND 1e-6 | dense | fill (GT) | #bricks | float | McNemar p vs ep2 (0 / 1e-6) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT | — (BrickGPT SFT) | — | 0 | 131 | .137 | .160 | .099 | .115 | .130 | .280 (.320) | 130.4 | .832 | <1e-4 / <1e-4 |
| ep2 | DPO (β .1) | 284 prefix (chair/table) | 36 | 131 | .443 | .489 | .359 | .374 | .244 | .328 (.320) | 105.9 | .511 | ref |
| ep4 | DPO (β .1) | 284 prefix (chair/table) | 72 | 131 | .618 | .626 | .420 | .420 | .313 | .361 (.320) | 126.8 | .359 | 0.00082 / 0.0064 |
| LD-36* | LD-DPO (β .1, α .5) | 284 prefix (chair/table) | 36 | 131 | .527 | .595 | .435 | .473 | .252 | .338 (.320) | 98.2 | .397 | 0.12 / 0.038 |
| LD-72* | LD-DPO (β .1, α .5) | 284 prefix (chair/table) | 72 | 131 | .702 | .756 | .458 | .481 | .359 | .399 (.320) | 110.0 | .237 | <1e-4 / <1e-4 |
| M1* | LD-DPO (β .1, α .5) | 470 multi-cat | 120 | — | — | — | — | — | — | — | — | — | — | dev131 not run |
| M2* | LD-DPO (β .1, α .5) | 754 union | 192 | — | — | — | — | — | — | — | — | — | — | dev131 stopped 36/131 |
| M2-72* | LD-DPO (β .1, α .5) | 754 union | 72 | — | — | — | — | — | — | — | — | — | — | step-72 ckpt of the 192-step M2 run; dev131 not run |

### devcat (n=201 captions; multi-category)

| model | loss | train pairs | steps | n | Stable@1 tol0 | Stable@1 tol1e-6 | S&ND tol0 | S&ND 1e-6 | dense | fill (GT) | #bricks | float | McNemar p vs SFT (0 / 1e-6) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT | — (BrickGPT SFT) | — | 0 | 201 | .209 | .269 | .129 | .169 | .219 | .454 (.482) | 139.8 | .731 | ref |
| ep2 | DPO (β .1) | 284 prefix (chair/table) | 36 | — | — | — | — | — | — | — | — | — | — | devcat not run |
| ep4 | DPO (β .1) | 284 prefix (chair/table) | 72 | — | — | — | — | — | — | — | — | — | — | devcat not run |
| LD-36* | LD-DPO (β .1, α .5) | 284 prefix (chair/table) | 36 | 201 | .388 | .557 | .244 | .313 | .408 | .540 (.482) | 99.9 | .443 | <1e-4 / <1e-4 |
| LD-72* | LD-DPO (β .1, α .5) | 284 prefix (chair/table) | 72 | 201 | .398 | .612 | .239 | .333 | .418 | .546 (.482) | 114.0 | .383 | <1e-4 / <1e-4 |
| M1* | LD-DPO (β .1, α .5) | 470 multi-cat | 120 | 201 | .333 | .502 | .174 | .259 | .433 | .573 (.482) | 134.7 | .498 | 0.0059 / <1e-4 |
| M2* | LD-DPO (β .1, α .5) | 754 union | 192 | 201 | .368 | .547 | .224 | .269 | .433 | .532 (.482) | 159.0 | .453 | 0.00026 / <1e-4 |
| M2-72* | LD-DPO (β .1, α .5) | 754 union | 72 | 201 | .418 | .642 | .179 | .259 | .532 | .604 (.482) | 135.4 | .353 | <1e-4 / <1e-4 |
