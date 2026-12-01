# CLIP / DINOv2 on renders (higher = closer to caption / GT render)

## all

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| gt | 131 | 0.3332 [0.3298, 0.3366] (n=131) | – | – | – | – | – |
| prefix | 131 | 0.3270 [0.3231, 0.3309] (n=131) | – | 0.8873 [0.8797, 0.8947] (n=131) | – | 0.9682 [0.9657, 0.9705] (n=131) | – |
| sft | 131 | 0.3221 [0.3178, 0.3264] (n=131) | -0.0049 [-0.0098, 0.0000] (n=131) | 0.8783 [0.8711, 0.8854] (n=131) | -0.0090 [-0.0146, -0.0034] (n=131) | 0.9650 [0.9625, 0.9675] (n=131) | -0.0031 [-0.0063, -0.0001] (n=131) |

## >1.5x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 11 | 0.3047 [0.2897, 0.3202] (n=11) | – | 0.8464 [0.8287, 0.8637] (n=11) | – | 0.9628 [0.9563, 0.9690] (n=11) | – |
| sft | 19 | 0.3024 [0.2920, 0.3132] (n=19) | -0.0183 [-0.0313, -0.0048] (n=19) | 0.8554 [0.8380, 0.8730] (n=19) | -0.0228 [-0.0383, -0.0074] (n=19) | 0.9587 [0.9506, 0.9661] (n=19) | -0.0110 [-0.0216, -0.0011] (n=19) |

## >2x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 5 | 0.3041 [0.2917, 0.3155] (n=5) | – | 0.8263 [0.8071, 0.8430] (n=5) | – | 0.9601 [0.9557, 0.9643] (n=5) | – |
| sft | 7 | 0.3011 [0.2820, 0.3221] (n=7) | -0.0238 [-0.0445, -0.0032] (n=7) | 0.8263 [0.8042, 0.8469] (n=7) | -0.0211 [-0.0396, -0.0075] (n=7) | 0.9561 [0.9449, 0.9670] (n=7) | -0.0105 [-0.0255, 0.0045] (n=7) |

Bootstrap 95% CI over captions (paired for the differences). Long-build subsets are chosen by the model's own output, so they are descriptive, not a controlled comparison.
