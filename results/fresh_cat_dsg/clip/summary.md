# CLIP / DINOv2 on renders (higher = closer to caption / GT render)

## all

| model | captions | clip | clip − sft | dino_vs_gt | dino_vs_gt − sft | clip_img_vs_gt | clip_img_vs_gt − sft |
|---|---|---|---|---|---|---|---|
| gt | 127 | 0.3220 [0.3178, 0.3261] (n=127) | – | – | – | – | – |
| sft | 127 | 0.3153 [0.3107, 0.3198] (n=127) | – | 0.8792 [0.8703, 0.8877] (n=127) | – | 0.9677 [0.9649, 0.9705] (n=127) | – |
| ld72 | 127 | 0.3129 [0.3089, 0.3167] (n=127) | -0.0024 [-0.0070, 0.0023] (n=127) | 0.8833 [0.8757, 0.8904] (n=127) | 0.0040 [-0.0026, 0.0108] (n=127) | 0.9672 [0.9643, 0.9700] (n=127) | -0.0005 [-0.0031, 0.0022] (n=127) |

## >1.5x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − sft | dino_vs_gt | dino_vs_gt − sft | clip_img_vs_gt | clip_img_vs_gt − sft |
|---|---|---|---|---|---|---|---|
| sft | 30 | 0.3058 [0.2958, 0.3145] (n=30) | – | 0.8600 [0.8442, 0.8762] (n=30) | – | 0.9648 [0.9587, 0.9705] (n=30) | – |
| ld72 | 23 | 0.3188 [0.3099, 0.3277] (n=23) | -0.0008 [-0.0119, 0.0093] (n=23) | 0.8660 [0.8500, 0.8807] (n=23) | -0.0089 [-0.0264, 0.0083] (n=23) | 0.9612 [0.9532, 0.9689] (n=23) | -0.0029 [-0.0085, 0.0029] (n=23) |

## >2x GT (captions where that model's build exceeds it)

| model | captions | clip | clip − sft | dino_vs_gt | dino_vs_gt − sft | clip_img_vs_gt | clip_img_vs_gt − sft |
|---|---|---|---|---|---|---|---|
| sft | 13 | 0.3031 [0.2847, 0.3169] (n=13) | – | 0.8385 [0.8136, 0.8649] (n=13) | – | 0.9571 [0.9477, 0.9658] (n=13) | – |
| ld72 | 7 | 0.3071 [0.2931, 0.3204] (n=7) | -0.0170 [-0.0380, 0.0021] (n=7) | 0.8460 [0.8210, 0.8710] (n=7) | -0.0230 [-0.0432, -0.0044] (n=7) | 0.9539 [0.9389, 0.9694] (n=7) | -0.0089 [-0.0189, 0.0012] (n=7) |

Bootstrap 95% CI over captions (paired for the differences). Long-build subsets are chosen by the model's own output, so they are descriptive, not a controlled comparison.
