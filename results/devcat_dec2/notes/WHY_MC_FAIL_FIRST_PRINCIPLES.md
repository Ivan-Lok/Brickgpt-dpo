# 第一性原理：點解 M1 / M2 贏唔到 LD-72 — Opus 2026-12-02 19:30Z

唯讀，冇郁部機。延續 `OPUS_MC_DIAGNOSIS.md`（overdose、1x1 shortcut、pair 數無關）同 `prefix_big/OPUS_DATASET_REVIEW.md`，唔重複。
數據：devcat n=201 四個 model 嘅 `per_sample.jsonl`、S3 `xfer/cat/devcat.jsonl`（GT）、`prefix_big/train_union.jsonl`（CT 284 + MC 470）、`train_rewards_table.txt`。
Floating 用 connectivity proxy（同 Gurobi 吻合 100%，見舊診斷）。Code：`sheets/why_mc_fail/code/`。圖：`sheets/why_mc_fail/examples.png`。
標記：**[量]** = 直接量度；**[推]** = 由量度推論，未有直接實驗。

## 0. 由 DPO objective 出發（先講預測）
Loss = −log σ(β·[Δlogπ(chosen) − Δlogπ(rejected)])，加總晒 suffix 每個 token（LD：超出共同長度嘅 token 權重 .5）。
- 每對 pair 真正同「穩唔穩」有關嘅只係**分歧點第一粒磚**（rejected 第一粒就浮空，中位 index 1）。其餘 40–70 粒都係兩條「都合理」嘅續寫。
- 所以 margin 最平嘅升法唔係學「支撐」，而係：(a) 記住個別 sequence；(b) 學任何喺 chosen/rejected 之間一致嘅 global feature；(c) 將兩邊 logp 一齊壓低，令 mass 流去**數據以外**嘅 sequence（likelihood displacement）。
- 推出嚟嘅預測：
  - P1：local 支撐技能好快飽和，同 category 無關 → 加 in-category pair 唔會再加。
  - P2：model 輸出嘅變化方向，如果 pair 本身冇呢個方向，就一定係 displacement。
  - P3：displacement 嘅速度取決於 pair 對 model 有幾「陌生」（logp 越低，gradient 越大）× step 數。
  - P4：一啲 context 只喺好少 pair 出現（例如 empty prefix = 由零開始砌），呢度最易出現怪行為。

## 1. 因果鏈（按影響排序）

### ① Local 支撐技能：LD-72 已經學晒，M1/M2 冇再加（P1 ✓）
| devcat（剔走唔落地嘅 build） | SFT | LD-72 | M1 | M2 | GT |
|---|---|---|---|---|---|
| 懸空擺放率（擺落去嗰刻上下都冇接觸） | .099 | **.041** | .046 | .041 | .055 |
| 懸空磚最後仍然浮空（冇被上一層「救返」） | .46 | **.22** | .34 | .29 | .00 |
| 每個 build 嘅磚數 | 140 | 114 | 141 | 157 | — |
| 每個 build 未救返嘅懸空磚 | 6.3 | **1.0** | 2.2 | 1.8 | 0 |
- **[量]** 懸空擺放率 M1/M2 同 LD-72 一樣（.046/.041 vs .041）。LD-72 由 chair/table 學到嘅「唔好懸空擺」已經 100% 轉移去 19 個新類；M1 用 470 對同類 pair 都冇再降。
- **[量]** GT 本身都有 5.5% 懸空擺放（overhang），但全部被上一層「救返」（bridging）。所以穩定 = 少懸空 **加** 之後要補返。M1 喺第二步差咗（救返率 66% vs 78%），加上砌多 24% 磚 → 每個 build 未救返嘅懸空磚多一倍（2.2 vs 1.0）。
- **[推]** 救返係 SFT 學落嘅「整體結構計劃」（上一層要蓋過 overhang）。Displacement 侵蝕咗呢個 long-range 一致性（見 ③）。
- 例子：`examples.png` 第 C 行 bench（d77f648c）：LD-72 48 磚 h6 穩；M1 100 磚、22 粒懸空，1 粒冇救返 → 唔穩。

### ② 新發現：M1 有 15/201 個 build 根本冇落地（由 z=2 開始砌）（P4 ✓）
- **[量]** 第一粒磚 z>0：SFT 1、LD-72 0、LD-36 0、**M1 15**、M2 2。M1 輸畀 LD-72 嘅 47 個 prompt 入面，**11 個就係呢個原因**。
- **[量]** 源頭係 MC 入面 5 對 **empty prefix** pair（由零開始砌）：chosen 全部由 z=0 開始，rejected 由 z=2 / 2 / 12 / 16 / 1 開始（成座浮空）。CT 嗰 2 對 empty-prefix 嘅 rejected 都喺 z=0，所以 LD-72 冇呢個問題。
- **[量] 最清楚嘅例子**：
  - MC 只有 **1 對 guitar pair**，rejected = `4x2 (1,18,19) | 6x2 (0,18,1) | 6x2 (0,18,2) | …`。M1 喺 devcat **10/12 支 guitar** 都以 `6x2 (0,18,2)` 開始 → 全部浮空（guitar S：LD-72 .67 → M1 .17）。SFT 本身得 1/12 咁做。
  - basket pair 嘅 rejected 以 `2x6 (16,14,2) | 2x6 (16,8,2) | …` 開始。M1 嘅 pot（125ef534）輸出頭幾粒**逐粒一樣**（`2x6 (16,14,2) | 2x6 (16,8,2) | …`）→ 162 粒全部浮空；另外 1 個 basket 第一粒都係 `2x6 (16,14,2)`，再有 1 個 basket、1 個 pot 係同一個 x,y 但 z=3 / 8。M2 嘅 2 個 pot 第一粒都係 `2x6 (16,14,2)`。
- **[推]** 機制：empty-prefix 呢個 context 只有 5 對 pair 教；rejected 嘅第一粒被壓低，但後面嘅 rejected token（`6x2 (0,18,2)` 之類）權重低、SFT 本身鍾意，mass 就流咗去「rejected 嘅後半段」（squeezing / likelihood displacement）。結果 DPO 令 model 生成 **rejected 嘅片段**。未用 logprob 直接驗證（要 GPU）。
- 修返呢樣，M1 大約 .502 → ~.54（加返 11 個）——仍然低過 LD-72，所以唔係全部原因。

### ③ Displacement：輸出變大變高，但 pair 冇教呢個方向（P2、P3 ✓）
- **[量]** Pair 入面 chosen **唔係**更高、更多磚：MC chosen 高過 rejected 26%、矮過 33%；chosen 磚少過 rejected 56%（CT 58%）。
- **[量]** 但 M1/M2 輸出：磚數 / GT 中位 1.10 / 1.31（LD-72 .91）；高度 − GT 中位 +3 / +5（LD-72 +1）。方向同 pair 相反 → 唔係「學返嚟」，係 displacement 將 mass 推去數據以外。
- **[量]** Displacement 速度：同樣 step 72，rewards/chosen M1 −1.95 vs LD-72 −1.24（`train_rewards_table.txt`）。
- **[量→推]** 原因係 MC pair 對 SFT 嚟講更「陌生」：step 24 嘅 logps/chosen ÷ 平均 chosen 磚數：CT −60.9/57 ≈ **−1.07/磚**，MC −72.9/50 ≈ **−1.46/磚**（+37% NLL）；step 24 acc .73（M1）/.63（M2）vs .82（LD-72）。陌生 → σ(−margin) 大 → gradient 大 → 每步推多啲。再乘 120/192 steps。
- **[量]** M1 輸 LD-72 嘅 47 個：11 唔落地、6 只係 GT+3 層以上浮空（overbuild）、6 撞頂、24 正常高度浮空（①）。M2 48 個：2 / 9 / 10 / 27。

### ④ 點解 LD-72 zero-shot 反而好過 in-category pair
- **[量]** 支撐係幾何規則，token 寫嘅係座標唔係類別 → LD-72 喺 19 個冇見過嘅類，懸空擺放率 .099 → .041（低過 GT），救返率 .54 → .78（①）。
- **[量]** CT pair 嘅分歧點喺高處：chosen 第一粒 z 中位 7（MC 4；MC 44% 喺 z1–3）。Chair/table 嘅錯誤多數係「座位要有腳撐」，正正係最難、最通用嘅支撐情況；MC（車、船）多數係低處小 1x1 細節（rejected 第一粒 1x1：MC .53 vs CT .43）。**[推]** 所以 CT 嘅訊號更集中喺「支撐」本身。
- **[量]** CT pair 對 SFT 冇咁陌生（−1.07 vs −1.46/磚），72 steps → displacement 細（磚數 .91×GT，高度 +1）。
- **[量]** 已排除：多樣性（CT 284 對 / 149 caption，MC 470 / 252，每個 caption 都係 ~1.9 對）；rejected 浮空島大小（CT 中位 3、MC 2，差唔多）。

## 2. 一句總結
穩定靠一條同類別無關嘅 local 規則，72 steps 嘅 chair/table pair 已經學晒；MC pair 冇加到新技能，只係（a）因為對 SFT 更陌生、step 更多 → displacement 更大 → 砌大、砌高、少咗救返；（b）5 對 empty-prefix pair 令 M1 由半空開始砌（佔 M1 輸 LD-72 嘅 11/47）。

## 3. 對 round 2 嘅意思
1. **Pair filter 加一條（零成本）**：剔走 empty prefix pair，或者 rejected / chosen 冇 z=0 磚嘅 pair。R2 由 LD-72 harvest 都要 check。
2. **Eval 加兩個零 GPU 指標**：「第一粒磚 z=0」比率；同埋懸空擺放率 + 救返率（`code/outs.py`、`code/islands.py` 直接可用）。可以分得清「學到支撐」定「只係 drift」。
3. **Dose guard 啱方向**：R2 on-policy pair 由 LD-72 自己生成，應該冇咁陌生 → 每步 displacement 細啲；`rewards/chosen < −0.75` 就停係對嘅。可以加多一個指標：step 12 嘅 logps/chosen 每磚，如果低過 CT 水平（−1.07）就預期會推得快。
4. **唔好用加 in-category pair 嚟搵 gain**：local 技能已經飽和；剩低嘅 gain 喺「救返」（bridging）。如果要設計新 pair，應該係「rejected = 懸空後冇補上一層、chosen = 有補」，唔係更多類別。
5. **可選嘅 inference guard**：第一粒磚限制喺 z=0（同 collision check 一樣做 rejection）。會改 sampler，要 Ivan / red team 決定。

## Caveats
- 單 seed、fast sampler、devcat 曾用嚟揀 category。M1 冇 step-72 checkpoint，dose 同 data 未能完全分開（M2-72 由另一個 thread 評估）。
- ② 嘅機制（點解會生成 rejected 片段）未用 logprob 直接驗證。
- 救返率係 proxy：只計上下接觸，冇計 Gurobi 力學（tol0）。
