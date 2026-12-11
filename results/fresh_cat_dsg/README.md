# fresh_cat DSG + CLIP (AI-generated, Claude, 2026-12-11)
- v1 (original pipeline, PROTOCOL.md): RESULTS.md, raw/. SFT .413/.424, LD-72 .413/.429, GT .710/.742 (DS/Gem).
- v2 (category-neutral prompts, decided after v1, v2_neutral/PROTOCOL.md; code dsg/neutral/): v2_neutral/RESULTS.md.
  SFT .739/.471, LD-72 .733/.473, GT .915/.744; S&F 19.7/12.6 -> 27.6/16.5 (McNemar p=.13/.44). Used in final_v12 Table 1.
- CLIP (clip/, official metrics.py on East, Cycles 64spp OIDN): GT .3220, SFT .3153, LD-72 .3129 (diff -.0024 [-.0070,.0023]).
- Final-test DPO-36 (ep2) CLIP: ../final_test_dsg/clip_ep2/ (.3261, +.0047 [.0011,.0084] vs SFT); #bricks 111.7.
- Views: views/fc_{sft,ld72,gt}. Spend: DS ~$0.69 (incl. question gen), Gemini $0.19.
