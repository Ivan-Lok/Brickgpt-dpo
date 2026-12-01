# FVB pilot gate 評估（0 GPU；2026-12-01 ~04:00 ET；Sonnet eval thread）
輸入：East pilot 300 samples（50 cut × N=6），prefix_check，pool，原本 harvest2 source suffix（算多一個 sibling）。Pilot = 54.7 min 單機。
**DSG 狀態：pilot 96 個 eos+stable 候選只有 28 個有 DeepSeek 分（chair 候選 0/28 有分；dsg 檔 07:48Z 後冇更新）。** 所以每個數字報兩個界：strict（未評=唔合格，下限）/ optimistic（未評=合格，上限）。DSG 只可以令數字更低，所以 **optimistic 就係上限，gate 判斷唔受 DSG 影響**。
計入 cut：43（扣 near-scratch 2、first_flagged=0 嘅 phys 5）。chosen/rejected/pair 規則按 Fable 指示；pair 選法＝brick 比最近 1 嘅，每 cut 最多 2 對，sample 唔重複。

## 結果（j<4 + 原 suffix；括號 = j<6 + 原）
| | cuts | ≥1 chosen (optimistic) | ≥1 pair | pairs | pairs/box-h | 撞頂率 sibling | truncated-rejected pair |
|---|---|---|---|---|---|---|---|
| phys 全 | 24 | 8 (33%) | 8 | 13 (14) | 14.3 (15.4) | .229 | 0 |
| phys chair | 12 | 8 (67%) | 8 | 13 (14) | | .083 | 0 |
| phys table | 12 | **0** | 0 | 0 | | **.375** | – |
| shape table | 19 | 4 | 3 | 3 | 3.3 | .25 (.27) | 2/3 |
| 合計 | 43 | 12 | 11 | 16 (17) | **17.6 (18.6)** | .238 | 2 |
Strict 下限：chosen 只得 1 個 cut，0 pair。
Shape：10 caption 中 ≥1 chosen = 4（strict 1）。
Prefix class（全 type）：clean 23 cut → 9 有 chosen、14 pair；floating 16 → 1、1–2 pair；gurobi-unstable 4 → 2、1 pair；near-scratch 2（另計）→ 2 pair。Sibling stable 率：phys clean .40 / floating .19 / unstable .08；shape clean .59 / floating .10 / unstable .28。
Funnel（j<6 sibling，扣 excluded cut）：phys table 72 → eos 45 → stable 11 → eos&stable 9 → 入 P25–75 **0**（P10–90 得 4）；shape table 114 → eos&stable 44 → P25–75 9；`no_top`（detector 搵唔到檯面）phys table 8/72、shape 30/114。

## Gate 對照（Fable 預先講定）
- phys ≥40% cut 有 chosen：**fail**（上限 33%；chair 67% 過、table 0%）。
- shape ≥3/10 caption 有 chosen：上限 4/10 → 僅在 DSG 全過先過；strict 1/10。
- ≥30 對/box-h：**fail**（上限 17.6–18.6）。
- chosen 冇撞頂：by construction 過（eos 先 chosen）；但撞頂率 table .375 係結構問題：高 H 樓被 cap。
- Pair brick 比 0.8–1.25：已套用；冇套用嘅話 pair 只多 2 對。
- 所以：全量 FVB 以現 spec **唔會過 pilot gate**，而且係 DSG 都救唔到嘅（上限已 fail）。主因：(1) table 喺 P25–75 band 內 chosen = 0/12 phys，整條 table 線冇 chosen；(2) pair 全部 chair（13/16）+ rejected 全部係「unstable」；(3) floating/unstable prefix yield 極低（.08–.19）。

## Shortcut probe（j<4；n 太細，只供參考）
1-feature logistic、leave-cut-out CV（symmetrised，無 intercept）；tokens 用 regex proxy（冇 tokenizer）。
- capped2：n=16 pairs / 11 cuts：Δtokens .48、Δbricks .48、Δheight .47（chosen 較大比例 .44/.44/.13；height 81% 相等）。
- uncapped（n=34，但 30 係 chair）：.35 / .35 / .47。
- 冇 ratio filter（n=18）：.49 / .49 / .51。
→ 全部 <.75，冇長度 shortcut 證據；但 n≤34 同 11 個 cut，power 低。Δheight 幾乎全 0（chair 全 H=18 = 高度 cap 附近，table 對才有差）。
注意：chair 13 對 chosen/rejected 全部 H=18，即係 chair pair 學唔到「高度」，只係「穩定 vs 唔穩定」嘅局部差異，同 prefix-DPO 類似。

## 檔案
- `fvb_pilot_pairs_j4.jsonl`（16 對）、`_j6.jsonl`（17 對）：train 格式（同 edit_pairs/pilot_pairs.jsonl，加 cut_id / prefix_class / rejected_truncated / rejected_reason / chosen_dsg_status）。**全部 chosen_dsg_status=PENDING（optimistic 集）**，DSG 補齊後要過濾。
- `contact_sheet_8pairs.png`：8 對隨機（seed 20261201），灰=prefix、金=新 brick。
- `gate_tables.json`（所有 slice × j<4/6 × strict/optimistic）、`shortcut_probe_j4/j6.json`、code（fvb_gate.py 等，輸入 S3 pilot + src samples）。
- 肉眼：chair pair 差異細（背板缺角、浮 brick）；table 一對 shape 好明顯（chosen H=7 扁檯 vs rejected 兩條高柱 H=13 撞頂）；另一對 chosen 檯面 prop OK、rejected 太扁（H=5），方向啱。

---
# 更新（完整 DSG：pilot 232 eos 全評；stable&eos 候選含 chair 同 source suffix 全部有分，0 缺）
## v1（原 label）完整 DSG，43 cut，j<4+原（j<6）
- phys：≥1 chosen **7/24=29%**（chair 7/12，table 0/12）；shape ≥1 chosen 1/10 caption（0 pair）。
- pairs **11（12）= 12.1（13.2）/box-h**，全部 phys chair、rejected 全 unstable、truncated-rejected 0。clean prefix：6 cut 有 chosen、10 pairs；floating 1 cut/1–2 pairs；gurobi-unstable 0 pair。
- Gate：phys≥40% fail；shape≥3/10 fail；≥30 pairs/box-h fail。Shortcut probe：n=11（24 uncapped）全 chair、CV acc .33–.40（Δtokens/Δbricks）、.50（Δheight，全 H=18）；j<6 uncapped n=47 .62。
## v2-relative（Fable 規則；檔 `v2_relative.json`、`fvb_pilot_pairs_v2_j4.jsonl`）
d = (leg_frac, aspect) 到 P25–75 box 嘅 Euclid 距離（chair 0；搵唔到檯面=1.0）。phys 同 shape 規則按 Fable；兩邊套 0.8–1.25（括號 = 唔套 ratio）。
| j<4+原 | cuts | pairs | pairs/box-h | truncated rej | mean d ch / rej | probe CV (tok/brick/height) |
|---|---|---|---|---|---|---|
| 全部 valid 43 | phys chair 7/12 cut；phys table 1/12；shape 0/19（0/10 caption） | 13（15） | 14.3（16.5） | 0% | .015/.015（.016/.032） | .38/.38/.50（.37/.37/.43） |
| clean prefix 23 | phys chair 6/10；phys table 0/2；shape 0/11 | 10（11） | 11.0（12.1） | 0% | 0/0 | .15/.15/.50（.65/.65/.50） |
j<6+原：全部 16（19）pairs = 17.6（20.8）/box-h，phys table 3/12 cut（4 pairs），shape 0（1）；table pairs mean d ch/rej .143/.163（.101/.207）；clean 10（11）pairs 全 chair。
- 解讀：relative label 只係把 table phys 由 0 → 1–3 cut（2–4 對），shape 幾乎 0；pairs/box-h 仍 <21，gate 照 fail。Table pair 嘅 d 差（.10 vs .10 套 ratio 後）細，即 relative label 喺 table 幾乎冇「比例改善」信號。Shape 失敗原因：stable+eos+DSG 合格嘅 sibling 本身多數 d 都唔細（≤0.7× 條件難達）。Probe 樣本太細（n 10–19，全 chair 為主）。
