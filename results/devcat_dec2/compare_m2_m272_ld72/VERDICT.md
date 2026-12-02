# M2 vs M2-72 vs LD-72 — 睇圖評估（Opus, 2026-12-02 19:05Z）

數據：S3 generations（fast sampler, single pass）。floating proxy = connectivity（同 Gurobi floating 100% 吻合），所以「S」= S@1e-6 proxy。
覆蓋：devcat M2 201/201、M2-72 **92/201**（冇 sofa/tower/train/vessel；bus/car/guitar/jar/mug/piano 只有 4 條，pot 2）；dev131 M2 **3/131**、M2-72 **未跑**。
Sheets：同目錄 devcat_1..5.png（每類頭 2 條 object id，唔揀）、dev131_chair_table.png。紅色 = floating 磚。Stats：stats.txt。

## 數字（同一批 92 prompts）
| | S | 中位磚數 | H≥19 (ceiling) | fill>.6 (solid box) | floating 磚/build |
|---|---|---|---|---|---|
| GT | – | 120 | .00 | .25 | – |
| SFT | .15 | 118 | .04 | .13 | 14.1 |
| LD-72 | .57 | 102 | .09 | .27 | 2.0 |
| M2-72 | .58 | 138 | .14 | **.41** | **1.5** |
| M2 | .54 | 130 | **.27** | .34 | 5.8 |
全量 201：LD-72 .617 vs M2 .547（paired 48 輸 34 贏）。M2-72 vs LD-72（92）：14/13 打和。

## 睇圖結論
1. **M2（192 steps）最差**：stack-to-ceiling 好明顯 —— bus 企直變一幅牆（h20）、train/vessel 加支煙囪/塔頂到 h18、upright piano 成幅牆、dev131 table 變實心箱 h20。bench/sofa 加 backrest（chair/sofa 模板）。floating 多過 M2-72 四倍。
2. **M2-72（dose 啱）**：ceiling 大致冇咗、floating 最少，但係**最實心**（fill>.6 41% vs GT 25%）、磚最多 → 冇咗 overdose，densify 仲喺度。好處：bench backrest 砌得最好、grand piano 保持矮身（LD-72 砌成門框）、pot/jar 體積較似。壞處：birdhouse/guitar 變粗柱、lost 細節。**但佢未試過最易出事嘅扁平類（sofa/train/vessel/tower）同 dev131**，唔可以當贏咗。
3. **LD-72**：silhouette 最好 —— guitar 頸+身、bottle 樽頸、birdhouse 長柱、car/bus/train/vessel 乾淨低身、dev131 table/chair 似樣。問題：pot/jar 變幼柱加底座、grand piano 門框、bed → chair（L 形靠背）。
4. **三個都有嘅問題（嚟自 SFT / DPO 共通）**：
   - **Hollow 特徵全失**：basket、bowl、mug、bookshelf 嘅格 → 全部變實心磚（bowl GT h7–9 → 全部 h18 實心 cube，三個都輸）。
   - **Bed → chair 模板**（三個都係，M1 冇 chair pair 都係 → 嚟自 SFT）。
   - 冇一個保留 mug handle、twin tower、tiered pot 闊底。
5. **成長（vs SFT）**：floating 大減（14 → 1.5–2 粒/build），vehicles/bench/bookshelf 由散架變完整。

## Verdict
- **LD-72 仍然係主 model**；M2 唔好用（overdose → ceiling）。
- **M2-72 係唯一值得留嘅 multi-cat candidate**，但要等 devcat 全 201 + dev131 先判；預期係「同 LD-72 一樣穩，但更實心」→ 對 fidelity 冇著數。
- Round 2 要對付嘅唔再係 ceiling（72 steps 已解決），而係 **densify / hollow 消失**：pair 要有 fill 平衡（chosen 唔可以系統性實心過 rejected）、cap 1x1-shortcut pair。Hollow 類（bowl/mug/basket）poster 應列為 failure case。
