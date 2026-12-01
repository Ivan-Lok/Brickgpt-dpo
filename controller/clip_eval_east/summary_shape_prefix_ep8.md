# CLIP / DINOv2 on renders (higher = closer to caption / GT render)

## all

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| gt | 131 | 0.3332 [0.3298, 0.3366] (n=131) | – | – | – | – | – |
| prefix | 131 | 0.3270 [0.3231, 0.3309] (n=131) | – | 0.8873 [0.8797, 0.8947] (n=131) | – | 0.9682 [0.9657, 0.9705] (n=131) | – |
| shape_prefix_ep8 | 131 | 0.3168 [0.3117, 0.3217] (n=131) | -0.0103 [-0.0154, -0.0052] (n=131) | 0.8723 [0.8640, 0.8805] (n=131) | -0.0150 [-0.0216, -0.0086] (n=131) | 0.9610 [0.9583, 0.9636] (n=131) | -0.0072 [-0.0104, -0.0040] (n=131) |

## >1.5x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 11 | 0.3047 [0.2897, 0.3202] (n=11) | – | 0.8464 [0.8287, 0.8637] (n=11) | – | 0.9628 [0.9563, 0.9690] (n=11) | – |
| shape_prefix_ep8 | 31 | 0.3020 [0.2954, 0.3089] (n=31) | -0.0212 [-0.0283, -0.0137] (n=31) | 0.8341 [0.8203, 0.8474] (n=31) | -0.0380 [-0.0523, -0.0225] (n=31) | 0.9573 [0.9523, 0.9620] (n=31) | -0.0140 [-0.0206, -0.0076] (n=31) |

## >2x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 5 | 0.3041 [0.2917, 0.3155] (n=5) | – | 0.8263 [0.8071, 0.8430] (n=5) | – | 0.9601 [0.9557, 0.9643] (n=5) | – |
| shape_prefix_ep8 | 10 | 0.3033 [0.2968, 0.3102] (n=10) | -0.0206 [-0.0328, -0.0080] (n=10) | 0.8268 [0.8052, 0.8474] (n=10) | -0.0482 [-0.0624, -0.0337] (n=10) | 0.9563 [0.9513, 0.9619] (n=10) | -0.0147 [-0.0217, -0.0078] (n=10) |

Bootstrap 95% CI over captions (paired for the differences). Long-build subsets are chosen by the model's own output, so they are descriptive, not a controlled comparison.
