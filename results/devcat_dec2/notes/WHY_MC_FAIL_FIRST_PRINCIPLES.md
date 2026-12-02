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
  - P3：displacement 嘅速度取決於 pair 嘅性質 × step 數（第二輪：關鍵係 chosen/rejected 喺 ref 下有幾相似，唔係「陌生」）。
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
- ~~**[量→推]** 原因係 MC pair 對 SFT 嚟講更「陌生」（−1.46 vs −1.07/磚）~~ **[更正，第二輪]**：呢個數用咗 step 24 嘅 logp（已經訓練咗），唔係 reference。用頭 8 步（≈ ref）：CT −62.3/57 ≈ −1.09/磚，MC −59.3/50 ≈ −1.19/磚，只差 ~9% → **「陌生」唔成立**。見 §5.1 嘅新解釋。
- **[量]** M1 輸 LD-72 嘅 47 個：11 唔落地、6 只係 GT+3 層以上浮空（overbuild）、6 撞頂、24 正常高度浮空（①）。M2 48 個：2 / 9 / 10 / 27。

### ④ 點解 LD-72 zero-shot 反而好過 in-category pair
- **[量]** 支撐係幾何規則，token 寫嘅係座標唔係類別 → LD-72 喺 19 個冇見過嘅類，懸空擺放率 .099 → .041（低過 GT），救返率 .54 → .78（①）。
- **[量]** CT pair 嘅分歧點喺高處：chosen 第一粒 z 中位 7（MC 4；MC 44% 喺 z1–3）。Chair/table 嘅錯誤多數係「座位要有腳撐」，正正係最難、最通用嘅支撐情況；MC（車、船）多數係低處小 1x1 細節（rejected 第一粒 1x1：MC .53 vs CT .43）。**[推]** 所以 CT 嘅訊號更集中喺「支撐」本身。
- **[量]** LD-72 只係 72 steps → displacement 細（磚數 .91×GT，高度 +1）。（原本「CT 冇咁陌生」已更正，見 §5.2：真正差別係 CT 嘅 chosen/rejected 喺 ref 下差異較大。）
- **[量]** 已排除：多樣性（CT 284 對 / 149 caption，MC 470 / 252，每個 caption 都係 ~1.9 對）；rejected 浮空島大小（CT 中位 3、MC 2，差唔多）。

## 2. 一句總結
穩定靠一條同類別無關嘅 local 規則，72 steps 嘅 chair/table pair 已經學晒；MC pair 冇加到新技能，只係（a）step 更多（第二輪證實：同 data 72 步反而好過 LD-72）→ displacement 更大 → 砌大、砌高、少咗救返；（b）5 對 empty-prefix pair 令 M1 由半空開始砌（佔 M1 輸 LD-72 嘅 11/47）。

## 3. 對 round 2 嘅意思
1. **Pair filter 加一條（零成本）**：剔走 empty prefix pair，或者 rejected / chosen 冇 z=0 磚嘅 pair。R2 由 LD-72 harvest 都要 check。
2. **Eval 加兩個零 GPU 指標**：「第一粒磚 z=0」比率；同埋懸空擺放率 + 救返率（`code/outs.py`、`code/islands.py` 直接可用）。可以分得清「學到支撐」定「只係 drift」。
3. **Dose guard 啱方向**：`rewards/chosen < −0.75` 就停係對嘅。（原本講「MC pair 更陌生」已經喺第二輪更正，見 §5.1–5.2。）
4. **唔好用加 in-category pair 嚟搵 gain**：local 技能已經飽和；剩低嘅 gain 喺「救返」（bridging）。如果要設計新 pair，應該係「rejected = 懸空後冇補上一層、chosen = 有補」，唔係更多類別。
5. **可選嘅 inference guard**：第一粒磚限制喺 z=0（同 collision check 一樣做 rejection）。會改 sampler，要 Ivan / red team 決定。

## Caveats
- 單 seed、fast sampler、devcat 曾用嚟揀 category。M1 冇 step-72 checkpoint，dose 同 data 未能完全分開（M2-72 由另一個 thread 評估）。
- ② 嘅機制（點解會生成 rejected 片段）未用 logprob 直接驗證。
- 救返率係 proxy：只計上下接觸，冇計 Gurobi 力學（tol0）。

---
# 第二輪深入分析（2026-12-02 19:55Z，Ivan 要求繼續）
新數據：M2-72（M2 嘅 step-72 checkpoint）devcat 194/201 個 generation（S3 `east/.../devcat/mc_m2_ck72/`）；四個 run 嘅 `log_history.json`；`train_m3_balanced.jsonl`（586 對）。
所有 model 比較都用同一批 194 個 prompt。圖：`sheets/why_mc_fail/examples2_dose_hollow.png`。

## 5.1 Displacement 直接量度：同 data、唔同 dose（M2-72 vs M2）
| 194 prompt | S（floating=0） | 唔落地 | 磚/GT 中位 | H−GT 中位 | 撞頂 H≥19 | box fill>.6 | 懸空擺放率 | 懸空後仍浮空 |
|---|---|---|---|---|---|---|---|---|
| SFT | .263 | 1 | 1.00 | +0 | .04 | .18 | .086 | .46 |
| LD-36 | .557 | 0 | .79 | +0 | .01 | .34 | .060 | .28 |
| LD-72 | .613 | 0 | .90 | +0 | .06 | .34 | .037 | .22 |
| **M2-72**（union，72 步） | **.639** | 0 | 1.01 | +1 | .11 | **.49** | .030 | **.19** |
| M1（MC，120 步） | .490 | 15 | 1.07 | +3 | .16 | .44 | .044 | .34 |
| **M2**（union，192 步） | **.546** | 2 | 1.31 | +4 | .31 | .35 | .033 | .28 |
- **[量] M2 失敗主要係 dose，唔係 data**：同一份 754 對，72 步 → .639（仲高過 LD-72 .613），192 步 → .546。多出嚟嘅 120 步令：磚數 1.01→1.31×GT、撞頂 .11→.31、救返變差（.19→.28）、開始有唔落地 build。
- **[量] Data 嘅效果喺 72 步係「更實心」，唔係「更唔穩」**：M2-72 vs LD-72 穩定度相若，但 box rate .49 vs .34。
- **[量] 救返率係倒 U 型**：LD-36 .28 → LD-72 .22 → M2-72 .19（dose 啱）→ M2 .28 / M1 .34（overdose）。所以第一輪講嘅「救返差」主要係 overdose，唔係 pair 特徵。
- 例子（圖第 1–2 行）：train bea62459：M2-72 30 磚 h4 穩；M2 114 磚 h18，向上堆咗座塔 → 浮空。piano 8775d936：M2-72 67 磚 h7 穩；M2 142 磚 h20 撞頂。

## 5.2 Training log：displacement 幾時發生（直接量度）
| run | steps/epoch | ep1 rewards/chosen | ep2 | ep4 | ep4 logps/chosen（ref ≈ 頭 8 步） |
|---|---|---|---|---|---|
| LD-72 | 18 | −0.64 | −1.43 | **−1.11（回升）** | −61（ref −62） |
| M1 | 30 | −1.58 | −1.93 | −3.12 | −85（ref −59） |
| M2 | 48 | −1.21 | −1.91 | −4.56 | −111（ref −52） |
- **[量] LD-72 喺 epoch 3–4 chosen logp 回升返去 reference 水平**（−81 → −61）；M1 / M2 冇回升，一直跌。即係 LD-72 最後係「rejected 跌、chosen 企返穩」，M1/M2 係「兩邊一齊跌」= 教科書式 likelihood displacement。
- **[量] 每個 epoch MC data 推得快 2 倍**（ep1：−1.58 / −1.21 vs −0.64），但每一步只快 ~1.3–1.5 倍（step 24：−1.09 / −1.07 vs −0.78）。
- **[量→推] 點解推得快**：reference 下 chosen 同 rejected 嘅 logp 差：CT 23.5 nats，MC 12.8，union 16.2（頭 8 步）。即係 MC 嘅 chosen / rejected 對 SFT 嚟講**更相似**。Razin et al. 2024（likelihood displacement）：兩邊越相似，壓 rejected 時越會連 chosen 一齊壓低。呢個係推論，未做 per-pair 驗證（要 GPU forward）。
- **[推] LD-72 點解可以回升**：284 對 × 4 epoch，每對見 4 次、差異大（23.5 nats）→ model 可以分開兩邊。MC 差異細，要拉開 margin 只能兩邊一齊壓。

## 5.3 救返（bridging）同 pair 嘅邊個特徵有關
| pair suffix | 懸空擺放率 | 有救返嘅懸空 / 磚 | 懸空後仍浮空 | 最終 fill |
|---|---|---|---|---|
| CT chosen | .090 | **.090** | 0 | .296 |
| CT rejected | .163 | .090 | .45 | .281 |
| MC chosen | .055 | **.055** | 0 | .485 |
| MC rejected | .115 | .057 | .50 | .452 |
- **[量] Pair 嘅對比其實好乾淨**：rejected 入面「有救返嘅懸空」同 chosen 一樣多（CT .090/.090、MC .055/.057）；差別只係多咗「冇救返嘅懸空」。即係 pair 教嘅係「懸空之後唔補先係錯」，唔係「唔好懸空」。
- **[量] CT chosen 有多 1.6 倍 bridging 示範**（.090 vs .055／磚）：櫈座、扶手、檯面都係 overhang + 上一層補。
- **[推]** 所以 CT pair 對「救返」嘅訊號較強；不過 72 步時 M2-72（union）救返 .19 仲好過 LD-72 .22，所以呢個特徵係次要，dose 先係主因（5.1）。

## 5.4 中空物件（籃、碗、杯、罐、書架、鳥屋）點解變實心：唔係 SFT，係 DPO 本身
「內部 fill」= 每層（z≥1）bounding box 內圈（去咗外面一格）有幾多格被填滿。
| 194 prompt | 中空類 內部 fill | 中空類 S | 其他類 內部 fill |
|---|---|---|---|
| GT | .49 | 1.00 | .65 |
| SFT | .51 | .09 | .58 |
| LD-36 | .68 | .36 | .71 |
| LD-72 | .69 | .46 | .76 |
| M2-72 | .68 | .46 | .73 |
| M1 | .75 | .39 | .77 |
| M2 | .72 | .37 | .72 |
- **[量] SFT 冇變實心**（.51 vs GT .49）；**36 步 DPO 就已經變實心**（.68），同 pair 嚟自邊個類無關（LD-72 只用 chair/table pair .69 ≈ M2-72 .68）。所以係 DPO 嘅 objective 本身，唔係 MC data。
- **[量] 根源：喺 model 自己嘅分佈入面，「實心」同「穩」高度相關**。按內部 fill 分三份，P(穩)：
  - SFT .17 / .14 / **.36**
  - LD-72 .42 / .56 / **.83**
  - M2-72 .37 / .60 / **.85**
  - 而 GT 嘅中空物件 100% 穩 → 中空本身唔係問題，問題係 model 唔識喺中空上面 bridge。
- **[量]** Pair 層面：chosen 第一粒磚下面有嘢承托 .66，rejected .19；chosen 比 rejected 實 60%（union）。**[推]** 對一個唔識 bridge 嘅 model，「每粒磚下面都有嘢」嘅最平做法就係填實內部 → 中空特徵冇咗。呢個係穩定度 objective 嘅必然 shortcut，唔係 bug。
- 例子（圖第 3–4 行）：basket a8943da1：GT 內部 .21（矮籃），SFT .20 但 19 粒浮空；LD-72 / M2-72 / M2 全部變 258–301 磚嘅實心方塊（.96–1.00）。bookshelf 32131c4f：GT 有格（.48），SFT 得個框（.12）；LD-72 1.00、M2 一塊實牆。

## 5.5 對 M3（size-balanced 586 對，72 步，由 SFT 開始）嘅預測
M3 數據（量度）：586 對，CT 235；第一粒「rejected 1x1 only」.316 → .218 ✓；但整條 suffix chosen 磚較大仍然 61%（union 64%）；chosen 較實 59%（union 60%）；chosen 第一粒有承托 .67 vs rejected .19（冇變）；**仲有 4 對 empty-prefix + rejected 唔落地 嘅 pair**（bookshelf、basket ×2、pot）。
- **預測 1：穩定度 ≈ M2-72（floating-proxy S ≈ .60–.64），贏唔到 LD-72 有顯著性**。原因：dose 同 M2-72 一樣，data 相近。
- **預測 2：box rate 唔會收窄一半**（pre-reg 大概率唔過）。原因：densify 嘅動力係「承托 vs 懸空」呢個核心對比 + fill–穩定相關（5.4），size balance 只改咗第一粒磚，冇郁呢兩樣。預期 box rate 大約 .40–.49（M2-72 .49）。
- **預測 3：1x1 share 會升少少**（.08 → ~.10），因為第一粒 1x1 對比細咗。
- **預測 4：唔落地 build ≈ 0–2 個**（M2-72 72 步有齊 5 對都係 0；風險隨 dose 升）。建議照樣剔走嗰 4 對，成本零。
- 如果預測 2 錯（box rate 真係收窄一半），代表大磚 shortcut 係 densify 主因，我嘅 5.4 解釋要修正。

## 5.6 對 round 2 嘅具體建議（針對真正原因）
1. **Dose 係第一因**：72 步內 union data 已經 ≥ LD-72。R2 嘅 stop guard 應該睇 **logps/chosen 有冇回升**，而唔止 rewards/chosen 嘅絕對值。LD-72 健康嘅樣：epoch 3 之後 chosen logp 回升返 ref。如果 12 步 checkpoint 之間 chosen logp 一路跌、冇回升 → 停。
2. **揀相似度低嘅 pair**：pair 入面 chosen 同 rejected 嘅 ref logp 差太細（MC 12.8 nats）就最易 displacement。R2 harvest 已經有 ref model（LD-72）log prob，可以按「ref 差 / 磚」過濾或者排序（**[推]**，要 Fable / red team 判斷值唔值）。
3. **Densify 唔會靠 size balance 解決**。要針對「承托對比」：方向平衡規則（chosen 較實 ≤60%）係啱方向，但 union 已經係 60%，即係**呢條規則而家冇約束力**。要真係有效，可以試 ≤50%，或者加「內部 fill 同 GT 相若」嘅 chosen 篩選。
4. **加 bridging 示範**：揀 chosen 入面「有救返嘅懸空」多嘅 pair（CT .090 / 磚 vs MC .055）。呢類 pair 教 model 中空上面點 bridge，係唯一唔使填實都可以穩嘅路。
5. **剔走 empty-prefix / 唔落地 pair**（M3 仲有 4 對），eval 加「第一粒 z=0」。
6. 中空物件喺 poster 應該寫成已知限制：穩定度 objective 加上唔識 bridge 嘅 model = 填實係最平嘅解。

## 第二輪 Caveats
- M2-72 得 194/201（7 個未出），floating proxy（冇 tol0）。單 seed。
- 5.2 嘅「相似度 → displacement」同 5.4 嘅「shortcut」係推論；要 per-pair forward 先可以直接驗證。
