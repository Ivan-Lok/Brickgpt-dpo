# CLIP / DINOv2 on renders (higher = closer to caption / GT render)

## all

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| gt | 131 | 0.3332 [0.3298, 0.3366] (n=131) | – | – | – | – | – |
| prefix | 131 | 0.3270 [0.3231, 0.3309] (n=131) | – | 0.8873 [0.8797, 0.8947] (n=131) | – | 0.9682 [0.9657, 0.9705] (n=131) | – |
| rft_prefix_ep2 | 131 | 0.3215 [0.3173, 0.3256] (n=131) | -0.0055 [-0.0099, -0.0013] (n=131) | 0.8756 [0.8674, 0.8835] (n=131) | -0.0117 [-0.0173, -0.0061] (n=131) | 0.9645 [0.9619, 0.9671] (n=131) | -0.0037 [-0.0064, -0.0010] (n=131) |

## >1.5x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 11 | 0.3047 [0.2897, 0.3202] (n=11) | – | 0.8464 [0.8287, 0.8637] (n=11) | – | 0.9628 [0.9563, 0.9690] (n=11) | – |
| rft_prefix_ep2 | 23 | 0.3087 [0.2996, 0.3186] (n=23) | -0.0112 [-0.0217, -0.0017] (n=23) | 0.8398 [0.8221, 0.8575] (n=23) | -0.0236 [-0.0376, -0.0104] (n=23) | 0.9617 [0.9565, 0.9667] (n=23) | -0.0059 [-0.0120, -0.0001] (n=23) |

## >2x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 5 | 0.3041 [0.2917, 0.3155] (n=5) | – | 0.8263 [0.8071, 0.8430] (n=5) | – | 0.9601 [0.9557, 0.9643] (n=5) | – |
| rft_prefix_ep2 | 13 | 0.3012 [0.2924, 0.3101] (n=13) | -0.0107 [-0.0267, 0.0038] (n=13) | 0.8331 [0.8100, 0.8582] (n=13) | -0.0154 [-0.0313, -0.0005] (n=13) | 0.9596 [0.9531, 0.9664] (n=13) | -0.0013 [-0.0092, 0.0063] (n=13) |

Bootstrap 95% CI over captions (paired for the differences). Long-build subsets are chosen by the model's own output, so they are descriptive, not a controlled comparison.
