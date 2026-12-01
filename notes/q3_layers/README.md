# Q3：model 識唔識「層」？要唔要 z positional encoding？ (2026-11-30)

AI-generated (Claude) analysis。CPU only，冇 GPU job。Script: `layer_stats.py`（輸入 = generations/*.json，east box S3 copy）。

## 1. 格式 + tokenizer（east box 上嘅 BrickGPT tokenizer 實測）
`6x2 (12,18,0)\n` → `6|x|2| (|12|,|18|,|0|)\n` = 每粒 brick 10 tokens，每個座標（0–19）= 1 個 token。
- z 係每行明寫嘅 token → layer 係 **explicit**，唔需要 positional encoding 先知道。
- PE = Llama 嘅 RoPE（只係 sequence position，1D）。3D 鄰接（邊粒喺下面）要靠 attention 對數字 token 做 rectangle-overlap 推理。
- GT 排序：z 升序 → 同層內 x 降序 → y 降序（raster scan）。

## 2. 我哋 outputs 嘅 layer 結構（131 prompts）
| arm | z 倒退 | 跳層 | 同層排序錯 | bottom-unsupported bricks | layer fill (GT .488) | 高度 − GT |
|---|---|---|---|---|---|---|
| sft | 0% | 0% | 0.1% | 12.8% (GT 12.3%) | .424 | +1.3 |
| sft_support | 0% | 0% | 0.1% | 14.0% | .442 | +0.5 |
| prefix | 0% | 0% | 0.1% | 9.0% | .492 | +0.9 |
| prefix_ep4 | 0.8% (1 build) | 0.8% | 0.1% | 7.0% | .529 | +2.3 |

- Layer 「語法」近乎完美 → model 完全識分層。問題唔喺 PE / 層數表示。
- 「bottom-unsupported」= 正下方冇 voxel、z>0 嘅 brick。**GT 本身都有 12%**（靠之後上層 brick 吊住 = overhang / bridge）。Bottom-up autoregressive 要「先放一粒未穩嘅 brick，賭之後有人吊住」→ 呢個先係結構性難點（同 rollback/DPO 針對嘅嘢一致）。
- DPO 把 unsupported 由 12.8% 壓到 7–9%，同時 layer fill ↑（ep4 .529 > GT）→ 即係之前見到嘅 "blocky"/densify：用「填實」換穩定。

## 3. 文獻 / trick
- PolyGen (Nash+ 2020)：z-y-x 排序 + coordinate-type embedding + value embedding（learned，非 text）。
- LLaMA-Mesh (2024)、BrickGPT：座標當 plain text integer，靠 LLM 自己學。
- 可行 trick：layer separator line、z-conditioned prompt、learned 3D/z embedding。全部都要改 SFT 格式或架構 → 要由 base 重新 SFT（StableText2Brick ~47k structures）。

## 4. Thursday freeze 前可行性
- 加 z/3D positional embedding：❌（改架構 + full re-SFT，失去同 BrickGPT 可比性）。
- Layer separator token：❌ 唔值（model 已經 100% 跟層；要重 SFT）。
- ✅ 可以做：把上面張表放 poster 做 diagnosis（"failures are within-layer support, not layer representation"）；呢個係 0 GPU。
