# FVB pilot 2 評估（frozen v2 規則；0 GPU；Sonnet eval thread）
輸入：East pilot2（chairs 168 samples/42 cut，tables 104/26 cut，N=4；wall 3247 s = 0.902 box-h）；pools = Controller `*_clean.jsonl`；source suffix 算多一個 sibling（65/65 有 DSG）；DSG 完整（eos+stable 全評，missing 0）。Code：`pilot2.py`、`p2_extra.py`；數字 `pilot2_numbers.json`。
Near-scratch cut（10 chair + 1 table shape）另計、唔入分母。分母：phys = 49 cut（chair 32 + table 17），shape = 8 cut / 6 caption（pilot2 得 6 個 shape caption，唔係 10）。全部 cut 都係 clean prefix（Gurobi-unstable 已剔），所以 clean-only = all。

## Headline
**最終 pairs：39 對 = 30 chair（77%）+ 9 table（23%）**；as-run 同 cap-18 完全一樣（table sibling H>18 得 1%，冇入 pair）。
| Gate | 結果 | |
|---|---|---|
| phys ≥40% cut 有 pair | **26/49 = 53.1%**（chair 20/32 = 62.5%；table 6/17 = 35.3%） | PASS（table 單獨未夠 40%） |
| shape ≥3 caption 有 pair | **1/6 caption**（1/8 cut） | **FAIL** |
| ≥20 pairs/box-h | **43.2**（39/0.902） | PASS |
- 24 個 distinct caption 有 pair；pairs 標：phys 38 + shape 1。Rejected：38 unstable、1 truncated（truncated-rejected 佔 pair 1/39 = 2.6%）。
- Truncation rate（sibling，全 cut）：chairs 4.2%（7/168，height stop gt+3）、tables 3.8%（4/104 cap；cap-18 模擬 → 約 5%）。
- Mean d chosen vs rejected：全部 .050 / .052；**table pairs .215 / .225；phys-table 8 對 .242 / .242**；shape 1 對 0 / .083；chair 恒 0。→ table phys pair 冇比例改善信號：8 對中 6 對 rejected 本身已喺 P10–90（純係穩定性差異）。table pair 平均 H chosen/rejected 10.2/10.6。
- Shortcut probe（1-feature logistic、leave-cut-out CV）：全部 Δtokens .62、Δbricks .62、Δheight .54（n=39）；chair 30 對 .60/.60/.55；table 9 對 .70/.70/.40。全 <.75（power 低）。

## 1. As-run vs simulated cap-18（tables）
兩者 gate 數字相同（39 pairs、26/49 phys、1/6 shape）。Table sibling H>18 只佔 1.3%，chosen 候選 H>18 = 0。故 height cap 對 table 未係問題（唔似 pilot 1 嘅 .375 撞頂率——因為冇 height stop 且 clean prefix）。

## 2. Table chosen 候選（stable+eos+DSG 過，n=26/42）分佈
- H 分位 P10/25/50/75/90 = 7/9/12/14/17.5；GT prior（train tables）= 6/7/9/12/17 → chosen 候選比 GT 高（中位 12 vs 9）。Bricks P10–90 = 52/56/98/118/135。
- 入 P25–75 band 31%、入 P10–90 58%、搵唔到檯面 8%；d 分位 0/0/.16/.41/.78。
- DSG 過濾：table eos&stable sibling 17/42 DSG 唔過；chair 17/69。
- Candidate pair 被規則剔走（raw chosen×rejected、cap 前）：
  | | 候選 | 過 d | 過 ratio | 兩者都過 | 只被 d 剔 | 只被 ratio 剔 | 兩者都唔過 |
  |---|---|---|---|---|---|---|---|
  | phys table | 34 | 29 | 23 | 21 | 2 | 8 | 3 |
  | phys chair | 102 | 102 | 69 | 69 | 0 | 33 | 0 |
  | shape table | 11 | 5 | 8 | 2 | 6 | 3 | 0（11−5−8+2=0）|
  → chair/phys-table 主要被 ratio 剔；shape 主要被 d 剔（0.7× 條件）。Shape cut：9 個中 4 個冇任何 stable+eos+DSG 候選。

## 3. Chair / table 比例：見 Headline（30 : 9）。

## 4. Finding：table prefix 15/41 Gurobi-unstable（walk-back 後）
phys 7、legtop/midleg 3（2 legtop + 1 midleg）、tall 5（`prefix_check_pilot2_tables.jsonl`）。已由 Controller 剔走，剩 26 cut。

## 5. stab-h2（去 DSG floor；phys only，其餘同 v2；`stab_h2_pairs.jsonl`）
- **53 phys pairs**（連 shape 1 對共 54；檔入面只有 phys 53）= 59.9 pairs/box-h（含 shape 對）；v2 phys 38 對 → **DSG floor 剔走 15 對（−28%）**。
- Cuts with pair：phys 36/49 = 73.5%（chair 27/32、table 9/17）；chair 42 對 / table 11（+1 shape）；33 distinct caption；truncated rejected 2%；mean d ch/rej .067/.078；probe .55/.55/.50。cap-18 同。

## 檔案
`fvb_pairs_v2_as_run.jsonl`（39）、`fvb_pairs_v2_cap18.jsonl`（39）、`stab_h2_pairs.jsonl`（53）。格式同 pilot 1 pairs（cut_id、prefix_class、d_chosen/d_rejected、rejected_truncated 等）。
## 注意
- DSG 閾值 .8 + Q1 用 DeepSeek；unstable-eos 嘅 rejected 唔需要 DSG（冇評）。
- Shape 只得 6 caption，gate「≥3/10」嘅分母喺 pilot2 唔成立；按 1/6 報。
- 39 對入面 table 9 對中 8 對係 phys（純穩定性），所以「比例」信號只靠 1 對 shape。
