# CLIP / DINOv2 on renders (higher = closer to caption / GT render)

## all

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| gt | 131 | 0.3332 [0.3298, 0.3366] (n=131) | – | – | – | – | – |
| prefix | 131 | 0.3270 [0.3231, 0.3309] (n=131) | – | 0.8873 [0.8797, 0.8947] (n=131) | – | 0.9682 [0.9657, 0.9705] (n=131) | – |
| gtsft_prefix_ep4 | 131 | 0.3217 [0.3173, 0.3261] (n=131) | -0.0053 [-0.0099, -0.0007] (n=131) | 0.8814 [0.8728, 0.8900] (n=131) | -0.0059 [-0.0116, -0.0001] (n=131) | 0.9669 [0.9641, 0.9696] (n=131) | -0.0013 [-0.0044, 0.0018] (n=131) |

## >1.5x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 11 | 0.3047 [0.2897, 0.3202] (n=11) | – | 0.8464 [0.8287, 0.8637] (n=11) | – | 0.9628 [0.9563, 0.9690] (n=11) | – |
| gtsft_prefix_ep4 | 25 | 0.2969 [0.2884, 0.3046] (n=25) | -0.0186 [-0.0299, -0.0077] (n=25) | 0.8361 [0.8203, 0.8512] (n=25) | -0.0235 [-0.0342, -0.0131] (n=25) | 0.9604 [0.9550, 0.9653] (n=25) | -0.0064 [-0.0123, -0.0011] (n=25) |

## >2x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 5 | 0.3041 [0.2917, 0.3155] (n=5) | – | 0.8263 [0.8071, 0.8430] (n=5) | – | 0.9601 [0.9557, 0.9643] (n=5) | – |
| gtsft_prefix_ep4 | 14 | 0.2937 [0.2887, 0.2989] (n=14) | -0.0188 [-0.0313, -0.0061] (n=14) | 0.8161 [0.7970, 0.8348] (n=14) | -0.0300 [-0.0436, -0.0180] (n=14) | 0.9587 [0.9539, 0.9637] (n=14) | -0.0072 [-0.0161, 0.0003] (n=14) |

Bootstrap 95% CI over captions (paired for the differences). Long-build subsets are chosen by the model's own output, so they are descriptive, not a controlled comparison.
