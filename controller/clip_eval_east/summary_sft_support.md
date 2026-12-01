# CLIP / DINOv2 on renders (higher = closer to caption / GT render)

## all

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| gt | 131 | 0.3332 [0.3298, 0.3366] (n=131) | – | – | – | – | – |
| prefix | 131 | 0.3270 [0.3231, 0.3309] (n=131) | – | 0.8873 [0.8797, 0.8947] (n=131) | – | 0.9682 [0.9657, 0.9705] (n=131) | – |
| sft_support | 131 | 0.3267 [0.3218, 0.3314] (n=131) | -0.0003 [-0.0059, 0.0051] (n=131) | 0.8765 [0.8690, 0.8840] (n=131) | -0.0108 [-0.0174, -0.0042] (n=131) | 0.9646 [0.9618, 0.9674] (n=131) | -0.0035 [-0.0066, -0.0005] (n=131) |

## >1.5x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 11 | 0.3047 [0.2897, 0.3202] (n=11) | – | 0.8464 [0.8287, 0.8637] (n=11) | – | 0.9628 [0.9563, 0.9690] (n=11) | – |
| sft_support | 19 | 0.3016 [0.2894, 0.3138] (n=19) | -0.0184 [-0.0333, -0.0036] (n=19) | 0.8447 [0.8255, 0.8649] (n=19) | -0.0157 [-0.0296, -0.0009] (n=19) | 0.9558 [0.9481, 0.9624] (n=19) | -0.0098 [-0.0209, 0.0001] (n=19) |

## >2x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 5 | 0.3041 [0.2917, 0.3155] (n=5) | – | 0.8263 [0.8071, 0.8430] (n=5) | – | 0.9601 [0.9557, 0.9643] (n=5) | – |
| sft_support | 11 | 0.2935 [0.2799, 0.3053] (n=11) | -0.0180 [-0.0368, 0.0003] (n=11) | 0.8231 [0.8056, 0.8422] (n=11) | -0.0206 [-0.0368, -0.0043] (n=11) | 0.9521 [0.9416, 0.9615] (n=11) | -0.0138 [-0.0293, -0.0002] (n=11) |

Bootstrap 95% CI over captions (paired for the differences). Long-build subsets are chosen by the model's own output, so they are descriptive, not a controlled comparison.
