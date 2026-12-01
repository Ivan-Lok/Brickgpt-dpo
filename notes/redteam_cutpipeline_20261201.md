# Red-team：Fable「first-violation cut」pipeline（2026-12-01 02:20 ET）

只讀，冇郁 EC2。數字由 `notes/h2_blob_check/per_sample.json` 重算（batch 1，ep2 sampler，table 只計 eos）。

## 重算數據（新）
| Stable table（eos） | n | h_ratio | foot_ratio | n_ratio | 相對 aspect（h/√foot ÷ GT） | GT 高度 | model 高度 |
|---|---|---|---|---|---|---|---|
| 矮 ≥3 層 | 20 | .48 | .93 | **.41** | .56 | 13.5 | 6.5 |
| 唔矮 | 14 | 1.0 | .75 | .80 | 1.16 | **8.0** | 8.5 |

- 短腳檯**唔係等比例縮細**：footprint 幾乎同 GT 一樣大（.93），高度得一半 → 係「扁」。所以 Ivan「細冇問題、比例啱就得」嘅原則**支持**用比例規則，呢點 Fable 啱。
- 但「唔矮」嗰 14 個，GT 本身就矮（8 層）。即係 model 大約**永遠砌 6–9 層高**，唔理 GT。短腳 = model 嘅 height prior 撞正高 GT，唔係某一層「出錯」。
- 58 條 table caption 只有 4 條有高度字眼（coffee / low / tall / bar 之類）。

## 漏洞排名

### 1.【近乎致命，可修】Label 靠「呢條 caption 嘅 GT」，但 caption 冇講高度
- 「Square table, four straight legs」GT 可以係 16 層，亦可以係 8 層。Model 睇唔到 GT → 同一種 caption 有時獎高、有時唔獎 → 對 model 嚟講係 label noise。DPO 最後學到嘅係**平均「起高啲」**，即係一個 marginal height shift，唔係「relationship」。
- 加上 `h2_blob_check` 已見：truncated（撞高度停）嗰 31 個 h_ratio 1.39、GT 矮（9.9）→ model 喺矮 GT 都會衝頂。一個「起高啲」shift 會令呢批更差 → 重演 ep4 嘅 stack-to-ceiling。
- **Fix**：唔好同「呢個 GT」比，同**category prior**比：由 train GT 統計 table 嘅 leg fraction（腳高 / 全高）、aspect（h/√footprint）嘅 IQR，落喺 IQR 外先算違反。咁：(a) caption-agnostic，冇 noise；(b) 唔需要 GT → 任何 caption 都用得，冇 leak；(c) 真係教「比例」，同 Ivan 原意一致。Caption 有明確高度字眼先用 GT。

### 2.【高】50% brick 底線同短腳 pool 自相矛盾
- 短腳 stable 檯 n_ratio median **.41** → 原 build 本身已經低過底線。Chosen 由 cut 位續砌，要補到 ≥50% GT，即係腳要長返 + 檯面要齊 → 合格 chosen 係兩條尾巴嘅交集（stable 同高 本身係 trade-off：data 入面 stable ↔ 細）。
- **Fix**：底線改做相對 prior（例如 ≥ train GT 同 footprint 下 brick 數嘅 P25），或者直接攞走，靠比例規則 + IQR 擋「縮到幾粒」。

### 3.【高】Yield 好可能低過 gate
- 「最早違反層」喺短腳 build = 檯面嗰層，cut 位 = 腳頂 → 即係 §3c 嘅腳頂 cut（bonA 76% prefix 已經喺度）。喺 ep2 之下，砌完 3–4 層腳之後，model 嘅 mode 就係落檯面（佢頭先咪就係咁做）→ §3b #3「policy 嘅 mode 就係錯」。
- 現有 N=2：21 條有短腳 sample 嘅 caption 只有 5 條有合格 sibling（≈24%），而且嗰啲係由零 sample，唔係被困喺短腳 prefix。由短腳 prefix 續 N=4，per-sample 合格率可能 <15% → 每 cut yield <48%，貼住 40% gate。
- **Fix**：pilot 前 0-GPU 先計：每個短腳 build，**低一至兩層 cut**（腳中間）都試，唔好只 cut 腳頂；N=4 → 試 N=6 喺頭 10 個 cut。Gate 加「pair 數 ≥ 30 per box-h」。

### 4.【高】三個 detector 合一 = 範圍爆炸，VLM 部分應即刻砍
- VLM 數 layer 已經失敗過（LLM repair：DeepSeek 數錯層；DSG yes-bias，未驗證）。30-build 吻合測試要人睇、要時間，而且 Fable 自己講未驗證。
- 物理 detector = 現有 prefix-DPO，冇新嘢；同一個 cut 位（檯面第一個 overhang）物理同形狀都會響 → 兩種 label 喺同一 prefix 可以打交（物理話「檯面 brick 浮咗，換位」，形狀話「唔好落檯面，續腳」）。
- **Fix**：freeze 前只做**形狀規則 × table**一個 detector。物理已經有 ep2→ep4 數據；VLM 寫 future work。Poster 講「physics cut（已有）+ shape cut（新）= 兩種 first-violation branching」已經夠。

### 5.【中】Goodhart / 自己評自己
- Fable 嘅 eval 計劃係「Stable@1、高度比、brick 數比」——後兩樣就係 train 嗰條規則。升咗只證明 optimize 到規則。
- **Fix**：headline 用 fresh_test_200（Thu 一次）Stable@1 + 第二 judge DSG / 盲標；高度比只做 diagnostic。另加 truncation rate（撞頂）同 h_ratio **雙向**分佈（唔好只睇 mean，mean 會被高矮抵銷）。

### 6.【中】eos-only 統計有 selection bias
- Early stop 殺咗太高嘅 build（truncated 31 個，h_ratio 1.39）→ 只睇 eos 就會覺得「問題 = 太矮」。實際係「高度唔跟 caption」，兩邊都有。
- **Fix**：rejected 一定要包太高 / truncated sibling；但 truncated 做 rejected = length signal（chosen 永遠「啱啱好」）→ 報 |y_w|−|y_l|，L pair ≤ 1/3（§3b #4）。

### 7.【中】Credit 其實唔差，但 length 方向反轉
- 好消息：cut 後第一個 token 就分岔（「續腳」vs「落檯面」），信號同 prefix-DPO 一樣集中。呢點我唔同意 Fable 話「credit 冇 A 咁集中」——第一步差異好清楚。
- 壞消息：chosen 會系統性長過 rejected → DPO length bias 由「縮細」轉做「砌長」。配合 #1 = 衝頂風險。
- **Fix**：同 #1、#6；加 chosen NLL（rpo，A 已經用緊 1.0）。

### 8.【低】Leak / 數據量
- Train caption 有 GT，冇問題；但 pool 有 122 行同 fresh_test / eval 共用 caption 或 gt_bricks → 一定要用 `pool_leak_drop_prefix_ids.txt`。
- Batch 1 只有 20 個 stable 短腳 + 8 個 unstable 短腳，有重複 caption。50 cut 要等 West 再 harvest 1–2 批。
- Held-out pair acc ~60% 嘅老問題（red team #8）→ 新 arm 一樣要過 caption-disjoint held-out gate（≥70%）先 eval。

## Fatal vs fixable
- 冇一樣係絕對致命。#1 如果照原設計（逐 caption GT 比例）做，我會當致命：學到嘅係 height shift + 衝頂。改用 category prior 就解決。
- 最大不確定係 #3 yield，只有 pilot 答到。

## Verdict：做 pilot，但要縮細同改規則
1. **而家（0 GPU）**：cut finder 只做 table、形狀規則用 train-GT category IQR（leg fraction + aspect），唔用 per-caption GT。輸出：違反比例分佈、每個 build 2 個 cut 位（腳頂、腳中）。同時檢查：用 prior 判，batch 1 有幾多 build 違反（如果 < 15 個就未夠 pilot）。
2. **Tue 日頭 pilot**：30–50 cut，N=4（頭 10 個 N=6）。Gate（預先講定）：≥40% cut 有合格 chosen **且** pair ≥30/box-h **且** chosen 唔係 truncated。唔過 → 停，寫 negative result。
3. **Train 前**：caption-disjoint held-out pair acc ≥70%；監察 h_ratio 雙向、truncation rate、brick 數。
4. **砍**：VLM detector、「三 detector 合一」、per-caption GT 比例、50% 底線（或改 prior）。
5. 唔好搶 seed-2 replicate 同 A gate 嘅 GPU（red team #3 仍然係 poster 最弱一環）。
