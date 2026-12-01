# Odd non-general patterns (131 eval prompts), 2026-11-30
Figures: /mnt/project-files/examples_1130/odd_patterns_metrics.png, odd_patterns_examples.png
Scripts: diag_1130/an.py, an2.py, hgt.py (inputs: S3 east runs/final/{sft,prefix}, guard_harvest/eval/*; GT = eval messages)

| pattern | GT | SFT | sft_support | ep2 | ep3 | ep4 | sftsup_ep4 | DPO amplifies? |
|---|---|---|---|---|---|---|---|---|
| A low objects (GT<=10 layers, n=47) built to full height (>=18 layers) | 0/47 | 4 | 7 | 2 | 8 | 16 | 14 | YES, dose-dependent |
| builds with height>=18 (all) | .35 | .41 | .40 | .40 | .44 | .60 | .62 | YES |
| B layer identical to layer z-2 | .20 | .22 | .14 | .27 | .31 | .35 | .32 | YES, dose-dependent |
| B builds with >=6 consecutive copy-layers | .19 | .15 | .11 | .16 | .18 | .36 | .33 | YES at ep4 |
| C 1x1 share | .16 | .26 | .25 | .11 | .09 | .08 | .09 | YES (overshoots below GT) |
| C big-brick share | .36 | .17 | .20 | .31 | .39 | .39 | .36 | moves to GT, then above |
| D distinct first bricks /131 (top opening "1x2 (16,18,0)" in 30-43 builds) | 88 | 7 | 8 | 10 | 11 | 11 | 12 | NO (SFT origin) |
| mirror symmetry | .94 | .83 | .81 | .88 | .90 | .90 | .88 | no (closer to GT) |
| copying train GT (max cell-Jaccard vs 256 train GT, compared with vs other eval GT) | .51/.48 | .42/.38 | .44/.40 | .48/.45 | .50/.48 | .50/.48 | .42/.41 | no evidence |

Long builds (>1.5x GT bricks): ep4 n=24, median height 2.3x GT, footprint 0.95x -> "too tall / no stop", not wider.
Pair data (train_prefix.jsonl, 284 pairs): 1x1 share chosen .222 vs rejected .284; 2x6+6x2 chosen .189 vs rejected .132 -> DPO learns a brick-size shortcut. Both chosen and rejected end in EOS, so the full-height bias is not a direct EOS label; cause unverified.
Template collapse (Q1 thread): exact duplicate builds SFT 23 / sft_support 26 / ep4 35; see B_template_collapse.png.
Caveat: ep4 1x1 loss also removes SFT noise (chair rows look cleaner); GT-detail loss + noise loss are mixed.
