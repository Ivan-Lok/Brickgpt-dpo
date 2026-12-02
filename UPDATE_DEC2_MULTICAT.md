# Dec 2 update: multi-category DPO (M1, M2) vs LD-72

Updated Dec 2, 2026, ~2:30 PM ET · Ivan · Companion to [TEAM_UPDATE.md](TEAM_UPDATE.md)

**Bottom line:** two multi-category trainings (M1, M2) did **not** beat LD-72. LD-72 (trained only on 284 chair/table pairs) stays the main model, and it transfers zero-shot to 19 new categories. The loss is explained by over-dosing (too many DPO steps → likelihood displacement), a "big brick" shortcut in the pairs, and 5 empty-prefix pairs that taught M1 to start building in mid-air.

Eval set = **devcat**: 201 prompts, 19 categories never used in training (basket, bed, bench, birdhouse, bookshelf, bottle, bowl, bus, camera, car, guitar, jar, mug, piano, pot, sofa, tower, train, vessel). Single seed, fast sampler, rollback OFF, one sample per prompt. devcat was used to pick categories, so it is a DEV set; final numbers come from the sealed fresh test (Thu), which is **not** in this repo.

## 1. What we trained

| Model | Pairs | Steps | Start | Notes |
|---|---|---|---|---|
| LD-36 / **LD-72** | 284 chair/table prefix pairs | 36 / 72 | SFT | LD-DPO (`ld_alpha=0.5`, β .1, lr 2e-4). Current main model. |
| **M1** | 470 multi-category pairs (746 captions, SFT harvest) | 120 (4 epochs) | SFT | No chair/table pairs |
| **M2** | 754 = 284 chair/table + 470 MC | 192 (4 epochs) | SFT | Union |
| M2-72 | same as M2 | 72 | SFT | Dose control; only 92/201 devcat prompts evaluated so far |

## 2. Results (devcat, n=201)

Stable@1 at Gurobi tol 0 / 1e-6. S&ND = stable and not dense. Dense = fill > GT + .1. h = median height (GT median 11).

| Model | Stable@1 tol0 / 1e-6 | S&ND | dense | median bricks (GT 99) | hits ceiling (h≥20) |
|---|---|---|---|---|---|
| SFT | .209 / .269 | .129 / .169 | .22 | 100 | .01 |
| LD-36 | .388 / .557 | .244 / .313 | .41 | 76 | .00 |
| **LD-72** | **.398 / .612** | **.239 / .333** | .42 | 88 | .02 |
| M1 | .333 / .502 | .174 / .259 | .43 | 118 | .11 |
| M2 | .368 / .547 | .224 / .269 | .43 | 136 | .25 |

Paired McNemar (wins / losses per prompt):

- M1 vs LD-72: tol0 37/50 (p=.20), tol1e-6 25/47 (**p=.013, M1 worse**)
- M2 vs LD-72: tol0 38/44 (p=.58), tol1e-6 34/47 (p=.18), lower but n.s.
- Both beat SFT clearly (p < .01 at both tols).
- M2-72 vs LD-72 on the 92 prompts it has: 14/13, a tie. Stable like LD-72 but the most solid (fill>.6 in 41% vs GT 25%).

Per-category tables: `results/devcat_dec2/<model>/devcat_summary.txt` and `report_by_cat.txt`.

## 3. Why multi-category didn't help

1. **Over-dose → likelihood displacement.** Same 4 epochs, but 120/192 steps vs 72. Final rewards/chosen: LD-72 −1.37, M1 −3.41, M2 −3.70 (chosen log-prob falls ~34–37 nats vs ~14). Probability mass moves to sequences outside the data: builds get bigger and taller (+34% / +51% bricks; 39–47% of builds ≥5 layers above GT vs 22%). The pairs don't teach this direction: chosen is usually *shorter* than rejected. Table: `results/devcat_dec2/notes/train_rewards_table.txt`.
2. **Pairs teach "avoid 1x1 bricks", not "add support".** The rejected branch floats at its very first brick (median index 1), and that brick is a 1x1 in 53% of MC pairs (43% for chair/table). 1x1 share drops .25 (SFT) → .09 (LD-72) → .07 (M1), average brick area 4.1 → 7.3, but floating bricks don't drop further.
3. **5 empty-prefix pairs made M1 build in mid-air.** 15/201 M1 builds have no brick on the ground (SFT 1, LD-72 0). That is 11 of M1's 47 losses to LD-72. In each of those 5 pairs the rejected build starts above z=0, and M1 reproduces fragments of the *rejected* sequence (e.g. 10/12 guitars start with the same floating brick as the single guitar rejected example). See row A, B and 4 of `docs/img/devcat/why_mc_fail__examples.jpg`.
4. **More pairs per category ≠ more gain.** Spearman(pairs per category, M1 − LD-72) = −0.06. Car has 72 pairs and drops .67 → .33.
5. **Why LD-72 transfers:** support is a geometric rule written in coordinates, not category tokens. LD-72 cuts the "placed with nothing under/over it" rate .099 → .041 on the 19 unseen categories; M1/M2 add nothing on top (.046 / .041).

Shared failure for all models: **hollow objects** (bowl, mug, basket, bookshelf cells) become solid blocks, and beds come out as chairs (a template from SFT; M1 has no chair pairs and still does it). Poster: list as failure cases.

Full reasoning (Cantonese): `results/devcat_dec2/notes/OPUS_MC_DIAGNOSIS.md`, `WHY_MC_FAIL_FIRST_PRINCIPLES.md`, `OPUS_DEVCAT_FAILURES.md`.

## 4. Renders

Red = floating brick (not connected to the ground). Columns are labelled on each sheet.

| Sheet | What it shows |
|---|---|
| [cmp_devcat_1 … 5](docs/img/devcat/) | GT / SFT / LD-72 / M2-72 / M2, first 2 objects of every devcat category (not cherry-picked) |
| [cmp_dev131_chair_table.jpg](docs/img/devcat/cmp_dev131_chair_table.jpg) | Same models on chairs/tables |
| [why_mc_fail__examples.jpg](docs/img/devcat/why_mc_fail__examples.jpg) | Guitar in mid-air, pot copying a rejected sequence, over-built bench, the empty-prefix training pairs |
| [why_mc_fail__examples2_dose_hollow.jpg](docs/img/devcat/why_mc_fail__examples2_dose_hollow.jpg) | Over-dose and hollow-object failures |
| [devcat_gains_piano_bench_car_bookshelf.jpg](docs/img/devcat/devcat_gains_piano_bench_car_bookshelf.jpg) | Where LD-72 gains most vs SFT |
| devcat_fail_{tall,vehicles,vessels_bed}.jpg, devcat_flat_*.jpg | LD-72 zero-shot failures by type |
| PARTIAL_m1_m2_vs_ld72_*.jpg | Early M1/M2 comparison (partial run) |

## 5. Eval outputs in this repo

`results/devcat_dec2/{sft,ld36,ld72,m1,m2}/`:

- `generated_dataset.json`: every generated build (brick sequence) per prompt
- `per_sample.jsonl`: per-prompt metrics (stable at both tols, fill, height, bricks, failure type)
- `devcat_summary.txt/.json`, `report_by_cat.txt`, `FULL_READ.txt`, `vs_sft.txt`: summary tables and paired tests
- `failures.json`, `drift.json`: failure classification and drift features

`results/devcat_dec2/compare_m2_m272_ld72/`: verdict, stats and plotting code for the comparison sheets. `results/devcat_dec2/why_mc_fail_code/`: analysis scripts (floating islands, first-brick checks).

Not included: checkpoints, raw harvest logs and anything >1 MB (on S3), and the sealed fresh test sets.

## 6. What's next (tonight → Thu freeze)

- **Round 2 (iterative DPO):** start from LD-72, harvest new pairs with LD-72 itself, ≤72 steps with a displacement guard (stop if rewards/chosen drops >0.75 below LD-72). Drop empty-prefix pairs and pairs with no ground brick; balance first-brick size so the 1x1 shortcut can't be learned.
- **M3c:** union pairs cleaned with the same filters, from SFT, to test "do cleaned multi-category pairs help at the same dose?"
- New eval metrics for every run: share of builds whose first brick is on the ground; overhang rate and "rescued overhang" rate.
- Poster message: LD-DPO on chair/table pairs transfers to 19 new categories (.269 → .612 at tol 1e-6); adding multi-category pairs at 4 epochs did not help, and the dose diagnosis explains why.
