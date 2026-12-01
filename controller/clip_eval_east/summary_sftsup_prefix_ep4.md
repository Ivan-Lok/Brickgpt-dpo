# CLIP / DINOv2 on renders (higher = closer to caption / GT render)

## all

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| gt | 131 | 0.3332 [0.3298, 0.3366] (n=131) | – | – | – | – | – |
| prefix | 131 | 0.3270 [0.3231, 0.3309] (n=131) | – | 0.8873 [0.8797, 0.8947] (n=131) | – | 0.9682 [0.9657, 0.9705] (n=131) | – |
| sftsup_prefix_ep4 | 131 | 0.3159 [0.3113, 0.3205] (n=131) | -0.0111 [-0.0160, -0.0065] (n=131) | 0.8773 [0.8690, 0.8852] (n=131) | -0.0100 [-0.0157, -0.0044] (n=131) | 0.9639 [0.9611, 0.9667] (n=131) | -0.0042 [-0.0075, -0.0011] (n=131) |

## >1.5x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 11 | 0.3047 [0.2897, 0.3202] (n=11) | – | 0.8464 [0.8287, 0.8637] (n=11) | – | 0.9628 [0.9563, 0.9690] (n=11) | – |
| sftsup_prefix_ep4 | 31 | 0.3026 [0.2966, 0.3087] (n=31) | -0.0185 [-0.0272, -0.0096] (n=31) | 0.8503 [0.8343, 0.8657] (n=31) | -0.0125 [-0.0258, 0.0006] (n=31) | 0.9618 [0.9570, 0.9665] (n=31) | -0.0045 [-0.0106, 0.0014] (n=31) |

## >2x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − prefix | dino_vs_gt | dino_vs_gt − prefix | clip_img_vs_gt | clip_img_vs_gt − prefix |
|---|---|---|---|---|---|---|---|
| prefix | 5 | 0.3041 [0.2917, 0.3155] (n=5) | – | 0.8263 [0.8071, 0.8430] (n=5) | – | 0.9601 [0.9557, 0.9643] (n=5) | – |
| sftsup_prefix_ep4 | 17 | 0.2982 [0.2899, 0.3075] (n=17) | -0.0175 [-0.0300, -0.0053] (n=17) | 0.8244 [0.8061, 0.8410] (n=17) | -0.0246 [-0.0394, -0.0116] (n=17) | 0.9570 [0.9524, 0.9615] (n=17) | -0.0075 [-0.0142, -0.0011] (n=17) |

Bootstrap 95% CI over captions (paired for the differences). Long-build subsets are chosen by the model's own output, so they are descriptive, not a controlled comparison.
