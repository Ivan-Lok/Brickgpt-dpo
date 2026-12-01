# FVB full pool v1 report (auto, rerun fvb_full_cuts.py)
samples read 419; cuts 109; distinct captions 79

## by type|category
- phys|03001627: 51 cuts / 40 captions
- phys|04379243: 31 cuts / 27 captions
- shape|04379243: 27 cuts / 14 captions

## by kind
- first_unstable: 82 / 67
- leg_top: 9 / 8
- mid_leg: 9 / 8
- tall: 9 / 8

## cut_frac (prefix/build) P10/25/50/75/90
- first_unstable: [0.082, 0.171, 0.396, 0.562, 0.848]
- leg_top: [0.26, 0.472, 0.496, 0.513, 0.679]
- mid_leg: [0.118, 0.231, 0.237, 0.3, 0.324]
- tall: [0.221, 0.243, 0.273, 0.412, 0.457]
- ALL: [0.091, 0.204, 0.34, 0.536, 0.827]

## near-scratch share
- first_unstable: 12 (0.146)
- leg_top: 0 (0.0)
- mid_leg: 1 (0.111)
- tall: 0 (0.0)
- ALL: 13 (0.119)

phys walked back share: 0.451
drops: {"samples": 419, "phys_flag_idx0_empty_prefix": 40, "phys_walked_back": 45, "not_eos": 81, "pilot_dup_phys": 23, "shape_notop_or_lowtop": 25, "pilot_dup_shape": 11, "leak": 2, "dup_prefix": 1}
