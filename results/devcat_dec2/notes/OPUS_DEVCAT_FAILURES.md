# Why LD-72 fails on new categories (devcat, zero-shot) — Opus red team, 2026-12-02 01:50 ET
Data: devcat 201 prompts / 19 categories. Script: scratch devcat_ana.py. Sheets: sheets/devcat_fail_{vessels_bed,tall,vehicles}.png
(GT | SFT | LD-72; LD-72 failures first; red = floating bricks). Fast sampler, single seed.

## Numbers
- LD-72 failure types at tol0: 80 stable / **77 floating** / 44 physics collapse. **64% of failures are floating pieces**, not collapse under load.
- Similarity to GT (voxel IoU): LD-72 .28 vs SFT .26 — about the same. DPO did not make shapes more object-like, nor less.
- Hits the height cap of 18 layers: LD-72 54% vs GT 32%. bowl 90% (GT 0%), mug 92% (GT 8%), bed 67% (GT 17%) → stack-to-ceiling.
- Chair/table template pull (IoU ≥ .5 with some dev131 chair/table output): sofa .58, bench .50, piano .50, bookshelf .42, basket .40; 0 for containers and vehicles.

## Three kinds of failure
1. **Doesn't look like the object at all (round, hollow containers: bowl, mug, pot, jar, bottle, basket).** SFT already can't build these: it gives a rough blob with lots of floating bricks. LD-72 turns them into a solid tall lump stacked to the ceiling (bowl GT has 6–9 layers, LD-72 has 18), and the rim / handle overhangs float. → The problem is the base model's ability (round + hollow), not stability. DPO can't fix it.
2. **Pulled into a chair/table template (bed, birdhouse, partly bench/sofa).** Beds come out as "solid backrest + seat" chairs (bed #1, #3, #4); birdhouse #1 comes out as a chair. A side effect of training only on chair/table. For bench, sofa and piano this template happens to fit → these are exactly the categories where stability gains a lot (bench .08→.75, piano .17→.92).
3. **Right shape, physics just short (bus, train, car, vessel).** Shape is close to GT (IoU .35–.54). Most failures are "stable@1e-6 only" or 1–2 floating bricks. Tol 1e-6 Stable is high (bus .83, train .92, car .67, vessel .75). → Real near-misses; a few more pairs from these categories might be enough.

## What this means for harvest / training
- High value: vehicles (type 3) + bed/bench/sofa/piano/bookshelf (furniture-like; LD-72 also has to unlearn the chair template on bed).
- Low value: bowl/mug/pot/jar/bottle/basket. Chosen will be hard to find; even when found it's an "unlike the object but stable" lump, which teaches stack-to-ceiling. Suggest capping their pair share at ≤5% each, or skipping them.
- On the poster: "LD-DPO transfer works for furniture-like and boxy categories; round hollow containers are limited by the base model".
