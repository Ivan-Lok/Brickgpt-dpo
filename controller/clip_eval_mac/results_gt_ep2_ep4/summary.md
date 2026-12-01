# CLIP / DINOv2 on renders (higher = closer to caption / GT render)

## all

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| gt | 131 | 0.3332 [0.3298, 0.3366] (n=131) | – | – | – | – | – |
| prefix | 131 | 0.3270 [0.3231, 0.3309] (n=131) | – | 0.8873 [0.8797, 0.8947] (n=131) | – | 0.9682 [0.9657, 0.9705] (n=131) | – |
| prefix_ep4 | 131 | 0.3244 [0.3203, 0.3286] (n=131) | -0.0026 [-0.0068, 0.0016] (n=131) | 0.8834 [0.8746, 0.8920] (n=131) | -0.0039 [-0.0093, 0.0014] (n=131) | 0.9689 [0.9663, 0.9716] (n=131) | 0.0008 [-0.0020, 0.0035] (n=131) |

## >1.5x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 11 | 0.3047 [0.2897, 0.3202] (n=11) | – | 0.8464 [0.8287, 0.8637] (n=11) | – | 0.9628 [0.9563, 0.9690] (n=11) | – |
| prefix_ep4 | 24 | 0.3035 [0.2959, 0.3109] (n=24) | -0.0149 [-0.0255, -0.0044] (n=24) | 0.8318 [0.8162, 0.8471] (n=24) | -0.0278 [-0.0407, -0.0159] (n=24) | 0.9634 [0.9600, 0.9669] (n=24) | -0.0037 [-0.0089, 0.0013] (n=24) |

## >2x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 5 | 0.3041 [0.2917, 0.3155] (n=5) | – | 0.8263 [0.8071, 0.8430] (n=5) | – | 0.9601 [0.9557, 0.9643] (n=5) | – |
| prefix_ep4 | 14 | 0.2985 [0.2910, 0.3059] (n=14) | -0.0132 [-0.0288, 0.0020] (n=14) | 0.8218 [0.8054, 0.8357] (n=14) | -0.0259 [-0.0369, -0.0156] (n=14) | 0.9599 [0.9565, 0.9633] (n=14) | -0.0052 [-0.0133, 0.0025] (n=14) |

Bootstrap 95% CI over captions (paired for the differences). Long-build subsets are chosen by the model's own output, so they are descriptive, not a controlled comparison.
