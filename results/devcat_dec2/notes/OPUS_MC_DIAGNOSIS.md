# 點解 multi-category LD-DPO（M1/M2）贏唔到 LD-72 — Opus 診斷 2026-12-02 17:55Z

唯讀，冇郁部機。數據：S3 `runs/ld_train/{ld_prefix_72,mc_m1,mc_m2}/log_history.json`、devcat generations（M1 全 201 條、M2 102 條）、`notes/prefix_big/train_union.jsonl`。
Script：scratchpad `feat.py / ana.py / pairs2.py / pairs3.py`（connectivity floating proxy；同 Gurobi `floating` 標籤 100% 吻合，喺 4 個 run 383 個 build 驗證過，所以 S@1e-6 = 冇 floating）。

## M1 全量結果（n=201，只有 tol 1e-6；tol0 要等 Gurobi）
| | S@1e-6 | 中位磚數 | 高過 GT 5 層以上 | H≥19 | 平均 floating 磚 |
|---|---|---|---|---|---|
| SFT | .269 | 100 | .13 | .03 | 10.1 |
| LD-36 | .557 | 76 | .10 | .00 | 4.4 |
| **LD-72** | **.617** | 88 | .22 | .06 | 1.4 |
| M1 | .502 | 118 | .39 | .15 | 9.0 |
| M2（n=102 重疊） | .549（LD-72 同一批 .588） | 133 | .47 | .31 | 5.1 |

**M1 vs LD-72：24 贏 / 47 輸，p=.009 → M1 明顯差過 LD-72**（partial 時睇落似打和，全量唔係）。

## 原因排序

### 1. Overdose → likelihood displacement（最強證據）
- 三個 run 都係 4 epoch、lr 2e-4，但 step 數 72 / 120 / 192。
- 最後一個 epoch 嘅 rewards/chosen：LD-72 **−1.37**、M1 **−3.41**、M2 **−3.70**（即係 chosen logp 跌 ~14 vs ~34–37 nats）。entropy .147 → .122 / .113。M2 loss .065、margin 5.2 → 已經死記。
- 就算同係 step 60–72，M1/M2 嘅 chosen reward 都係 −1.9 vs −1.37 → MC pair 每步推得更快，加上 step 多 1.7–2.7 倍。
- 被推走嘅機率去咗邊：**砌大啲、砌高啲**（磚數 +34%/+51%，高過 GT 5 層 39–47% vs 22%）。M1 normal 高度嘅 build 都差（S .52 vs .66）→ 唔止係 ceiling 問題，係整體 drift。
- LD-36 vs LD-72 已經見到同一條 dose curve（細啲、穩少啲）。

### 2. Pair 訊號其實係「唔好用 1x1」shortcut，MC 更嚴重
- 每對 pair 嘅分歧點：rejected 第一粒磚**就已經 floating**（中位 index 1），之後仲有 ~41–52 粒同結果無關嘅磚（chosen/rejected Jaccard .02–.04）。
- 第一粒 rejected 係 1x1：CT284 43%、**MC 53%**（car .58、vessel .68、camera .69）；chosen 第一粒 1x1 只有 26%/32%。
- 結果：1x1 比例 SFT .254 → LD-72 .086 → M1 .066；平均磚面積 4.1 → 6.1 → 7.3。模型學到「大磚 = 好」，唔係「要有支撐」→ floating 冇因此跌（M1 floating 磚仲多過 LD-72）。

### 3. 多啲 pair ≠ 多啲 gain（per-category 冇關係）
- 每類 pair 數 vs（M1 − LD-72）Spearman **−0.06**。car 有 72 對，S@1e-6 反而 .33 vs LD-72 .67（M1 car 中位 137 磚 vs GT 89）；sofa 43 對 .50 vs .75；camera 13 對 .33 vs 1.00。
- 多樣性低：480 對只係 252 個 caption，372 對共用同一個 final build。

### 4. 已排除 / 次要
- **EOS**：chosen/rejected 全部 764 對都有 EOS（`chosen_eos=rejected_eos=True`），所以唔係「chosen 有 EOS、rejected 冇」。EOS 機率係被 displacement 一齊拖低（見 1）。
- **Ceiling 喺 chosen 入面**：MC chosen 中位 H 9、只有 24% H≥18（rejected 28%）→ pair 本身冇教 stack-to-ceiling。反而 CT284 chosen 63% H≥18（chair/table 本身高）。
- **Prefix 位置**：MC prefix 佔 final build 53%，CT 50% → 差唔多。
- **Label noise**：chosen 全部冇 floating；26% tol0 唔穩只影響 physics，唔解釋 floating 上升。次要。
- **Chair template**：M1 冇 chair pair 都將 bed 砌成 chair → 嚟自 SFT，唔係 pair。

## 今晚 iterative DPO round 2 嘅修正
1. **由 LD-72 開始（base + ref = LD-72），唔好用 M1/M2**；固定 **≤72 steps**（唔好用 epoch 計），加 **displacement guard**：rewards/chosen < −1.5 就停（LD-72 嘅水平）。可以加 rpo_alpha（SFT on chosen）錨住 chosen logp。
2. **Suffix 截短 + 1x1 平衡**：chosen/rejected 都只保留 rollback 點之後頭 K≈8–10 粒，**唔要 EOS** → 訊號集中喺失敗嗰粒，去除長度/高度學習。再將「rejected 第一粒係 1x1 而 chosen 唔係」嘅 pair 限制喺 ≤ 原本比例（或者要求同 dims），斬斷大磚 shortcut。

## Caveats
- M1 tol0、M2 全量未出；單 seed、fast sampler。M1 冇 step-72 checkpoint，所以未能直接分開「dose」同「data」—— round 2 固定 72 steps 正好可以分開。
