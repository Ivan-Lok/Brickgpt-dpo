# Layer-cut branching DPO + masked infill：可行性同設計（2026-12-01）

> 只係 research / design，冇用 GPU、冇改 EC2。時間用 ET。Freeze = Thu 12/3 23:59 ET。

## TL;DR
- **Idea 1（layer-cut branching）：可行，而且係最貼近 Step-DPO 嘅做法。** 只係將 BoN 個 prefix pool 由「rollback 點」換成「DeepSeek 判斷嘅最後一層正確 layer」，其他 code（`bon_sample.py` / `bon_levels.py` / `bon_pairs.py`）幾乎照用。**建議做，趕得切 freeze**，前提係先過 20-cut pilot gate。
- **Idea 2（FIM / masked infill）：技術上做得到，仍然係 fine-tuning**（同一個 next-token loss，只係 data 重新排序 + sentinel）。但 inference 係 bottom-up，**infill 能力唔會直接幫到 Stable@1**；最有用嘅用法係做「legs repair 工具」生 localized DPO pair。**建議做 future work**，freeze 前唔好開。

---

## 1. 點解而家 BoN DPO 唔 generalize（背景）
- BoN pair：chosen / rejected 由第一粒新 brick 已經分岔（median Jaccard 0.03，~70 bricks 唔同）。
- DPO loss 係成條 sequence 嘅 logp 差 → signal 平均散落 ~70 粒 brick → **credit assignment diffuse**，model 易記 pair（train acc .92），held-out 得 .58–.62。
- 另一個原因：pair 數細（~300）→ memorize。Layer-cut 解第一個，唔解第二個。

---

## 2. Idea 1：Layer-cut branching DPO

### 2.1 做法
1. **揀 build**：BoN 已有 R（rough match）162 個 + X 52 個，全部 Gurobi stable，DeepSeek 已經寫咗「missing parts」理由（`bon_levels.py` abs3）。
2. **搵 cut layer**：餵 DeepSeek（render + 逐層 text grid，同 llm_repair v4 一樣格式）+ caption → 答「最後一層正確嘅 z」。cut = 最後一粒 `z ≤ z_cut` 嘅 brick 之後（BrickGPT order 係 z 由低到高，所以 layer cut = 乾淨嘅 prefix cut）。
   - 規則：cut 之後要剩 ≥ 2 層；cut prefix 本身要 stable（Gurobi tol0）；冇 floating brick。
   - **Fallback（唔靠 VLM 定位）**：每個 build 試 3 個固定 cut（height 1/3、1/2、2/3），由結果決定邊個 cut 有 F → 即係 Math-Shepherd / VinePPO 嗰種 MC rollout 估 value。
3. **Resample**：由 cut prefix 用 ep2 sample N=6（`bon_sample.py`，同一 rs setting、runaway cap、full event log → 遵守 harvest-once rule）。
4. **Judge**：`bon_levels.py` abs3 → F / R / X / unstable。
5. **Pair**（同一個 cut prefix 入面）：
   - chosen = F（stable tol0 + EOS + 唔 runaway）
   - rejected = 同 cut 嘅 sibling（R / X / unstable / runaway），**唔用原本 R build 做 rejected**（佢嘅 prefix 起點唔同 → 又變返 off-prefix）。
   - 冇 F 就冇 pair（唔強迫）。
   - length balance、small-share balance、≤2 pair / cut：照 BoN v2 規則。
6. **Train**：DPO from ep2，prompt = caption + cut prefix，response = continuation（同 prefix-DPO 一樣 format）。Arms：`lcut_ep2`（只 layer-cut pairs）、`lcut+bonA_ep2`（混）。Grad step match 返 bonA。

### 2.2 同已知方法比較
| 方法 | 分岔點點揀 | Label | 同我哋關係 |
|---|---|---|---|
| **Prefix-DPO（我哋已做）** | rollback 點（physics fail） | Gurobi | 分岔點 = **physics** 錯；layer-cut 分岔點 = **semantic** 錯 |
| **Step-DPO** | 人 / GPT-4 搵第一個錯 step，由嗰度 resample | 答案對錯 | **幾乎一模一樣**：locate first error → resample → 對嘅做 chosen、錯嘅做 rejected |
| **Full-Step-DPO / SVPO** | 每個 step 都打分 | step reward / MCTS value | 我哋冇 per-layer reward model，太重 |
| **TreeRPO / TreeRL** | tree 式分岔，sibling 比較做 advantage | 最終 reward | 我哋係 DPO 版本：只用一層分岔 + sibling pair |
| **VinePPO / Math-Shepherd** | MC rollout 由中間 state 估 value | 最終 reward | Fallback 方案（固定 cut + 睇 outcome）就係呢個 |
| **Token-level DPO** | 理論：sequence DPO = token-level credit | — | 解釋點解 shared prefix 越長，credit 越集中 |

**重點**：layer-cut 之後 chosen / rejected **仍然由 cut 後第一粒 brick 分岔**，但分岔只喺上半部（例如 30 粒而唔係 70 粒），而且 prefix 已經係「好」嘅 → signal 集中喺「上面點樣接落去」。改善係**程度上**，唔係質變。

### 2.3 Cost / time（估算，未實測）
- Gens：~160 cut × 6 = ~1000 continuation，但每個只係上半部（約 ½ 長度）→ 約 BoN full run 嘅 ½ GPU 時間。BoN full run 兩部機 ~4 h（含 judge）→ **layer-cut ~2–2.5 h 兩部機**。
- DeepSeek cut 定位：160 call × ~5 s ≈ 15 min，tokens 便宜（< $1）。
- Judge：~1000 abs3 call ≈ 30–40 min。
- Train + eval：每 arm ~1.5 h（同 bonA）。
- **EC2 錢**：~6–8 box-hour ≈ $8–10。
- Yield 估計：BoN F rate 17%/sample。如果 cut prefix 好，F rate 應該高啲；N=6 獨立計 P(≥1 F) ≈ 67%（樂觀）→ **約 60–110 pair**。

### 2.4 時間表（如果做）
| 時間（ET） | 做咩 |
|---|---|
| Tue 12/1 上晝（boxes 3 AM 後得閒） | 寫 `lcut_find.py`（DeepSeek cut）+ `lcut_pool.jsonl`；CPU only |
| Tue 下晝 | **Pilot 20 cuts**（一部機 ~30 min） |
| Tue 夜 | Gate 過咗 → full run（兩部機） |
| Wed 12/2 | pairs → train `lcut_ep2` + `lcut+bonA_ep2` → eval |
| Thu 12/3 | buffer / 第二 seed；23:59 freeze |

**Pilot gate**：
- ≥ 40% cut 有 ≥1 F continuation
- cut 位置 eyeball：Ivan / Opus 睇 10 個，≥ 7 個 cut 合理
- 對比：同一啲 build 由原 rollback prefix 開始 BoN 嘅 F rate；layer-cut 要高過佢，唔係就證明 cut 冇幫

### 2.5 Risks
- **VLM 定位錯**：DeepSeek 由 render 判斷「腳啱、上面錯」唔穩定 → fallback 用固定 3 cut + outcome。
- **Pair 數太少**：60–110 pair 唔夠解決 memorization；held-out pair acc 可能仍然低。要報 held-out pair acc（同 bonA 一樣 80/20 split）。
- **Selection bias**：只有 R / X build 先有 cut → 主要學「上半部」，對「腳本身錯」嘅 case 冇幫助（要靠 Idea 2）。
- **Length shortcut**：chosen 通常短過 runaway rejected → 照 BoN 做 length balance + 報 |y_w|−|y_l|。
- **Eval Goodhart**：pair 用 DeepSeek F/R label → headline 唔用 DeepSeek，用 Stable@1 + DINO / IoU / DSG judge。

---

## 3. Idea 2：Fill-in-the-middle / masked infill（「睇上面，填返腳」）

### 3.1 可唔可以用 causal LM 做？
- **可以，唔使 MLM。** FIM（Bavarian et al. 2022）：將 document 切做 prefix / middle / suffix，重排做
  `<PRE> prefix <SUF> suffix <MID> middle`（PSM），然後照用 next-token loss train。Causal attention 唔使改。
- 我哋嘅版本：
  ```
  caption ... <SUF> [上面 layers 嘅 brick lines] <MID> [腳 / 下面 layers 嘅 brick lines] <EOT>
  ```
  prefix 可以係空（填由 z=0 開始嘅腳）。Middle 仍然 z 由低到高。
- **仍然係 fine-tuning**：同一個 objective（cross-entropy next-token），只係 data transform。唔係「另一種 training」。MLM（BERT 式 bidirectional）先需要改 attention / objective，我哋唔需要。

### 3.2 實作重點
- **Sentinel 唔好加新 special token**：LoRA 唔 train embedding，新 token embedding 係 random → 學唔到。用現有 vocab 嘅罕見字串（例如 `### ABOVE:` / `### FILL:`），或者寫入 chat template 嘅 user turn：「Here are the upper layers: …. Write the bricks below z=k.」
- Data：由 StableText2Brick GT 自動生（隨機揀 split layer k，middle = z<k，suffix = z≥k），**無限量、零 label cost**。
- Mix rate：FIM 論文話 pretraining 時 50–90% FIM 唔傷 left-to-right；但 **fine-tuning 先學 FIM 效率差好多**（論文明講）→ 我哋 1B + LoRA 要好多 step 先學識。建議 mix 20–30% FIM + 70–80% 原本 L2R SFT，防止 L2R 退步。
- Inference：要自己寫 infill sampling（BrickGPT 嘅 collision / format check 要搬過去）；結束後拼返 middle + suffix → Gurobi check。

### 3.3 對我哋有冇用？
| 用法 | 有冇用 | 原因 |
|---|---|---|
| A. 純 auxiliary multi-task（train 完照用 bottom-up generate） | **唔肯定，可能好細** | Inference 從來唔會見到上面；p(腳 \| 上面) 唔等於 p(腳 \| caption)。可能令 model 學到「腳要撐住上面」嘅 representation，但冇證據，FIM 文獻都係話「唔傷」而唔係「幫 L2R」。 |
| B. **Legs repair → localized DPO pair** | **最有用** | 腳錯但上面啱嘅 build：保留上面，infill 腳 → stable + F 嘅做 chosen，原本做 rejected。兩邊上半部 **一模一樣** → 差異集中喺腳。正正補 Idea 1 處理唔到嘅「腳錯」case。亦係 LLM repair（已 stop：copy GT / off-caption）嘅 model-based 替代。 |
| C. 改 generation order（先上後下） | ❌ | 違反 BrickGPT bottom-up + rollback physics check；唔做。 |

- 注意用法 B 嘅 DPO：chosen / rejected 喺 bottom-up order 下，**仍然由第一粒 brick 分岔**（腳喺最前），但後面上半部 token 一樣 → logp 差主要嚟自腳，credit 比 BoN 集中好多。

### 3.4 Cost / time
- Code：FIM data builder + infill sampler + collision check 搬過去 ≈ 0.5–1 日。
- Train：FIM SFT LoRA ~1–2 h（要夠 step）。
- 驗證 infill 質素（腳有冇接到上面、stable 率）≈ 0.5 日。
- 再加 repair → pair → DPO → eval ≈ 1 日。
- **總共 ~2.5–3 日** → **趕唔切 Thu freeze**。

### 3.5 Risks
- 1B LoRA fine-tune 學 FIM 慢（論文結論），可能填出嚟嘅腳對唔準上面（座標要精準接住 underside）。
- L2R 退步（要監察 Stable@1 on SFT eval）。
- 新 sampler 冇 rollback / physics guard → 要另外寫。

---

## 3a. 擴展（Ivan 12/1 00:36 ET）：F build 都 cut
- 所有腳啱嘅 build（F 186 + R 淨係上面錯 ~79 + X ~10 ≈ 275）都喺「腳頂」cut，resample 上面 N=4。
- **修正 2.1 第 5 點**：原 build cut 位之後嗰段，本身就係 π(·|cut prefix) 嘅一個真 sample（autoregressive，prefix token 完全一樣）→ **原本 build 嘅上半部可以直接做 chosen（F）或 rejected（R/X）**，唔使驚 off-prefix。所以每個 cut 有 N+1 個 sibling。
- F build cut：chosen = 原本 F 上半部 / F sibling；rejected = 壞咗嘅 sibling。如果 6 個全部 F，冇 pair（= model 呢個 case 已經識）。
- 腳頂位置可以唔靠 DeepSeek：揀第一個 layer 佔地面積比下一層細好多（例如 seat/tabletop 面積 >2× 腳）嘅位 = deterministic cut；DeepSeek 只做 sanity check。
- 估計：~275 cut × 4 = ~1100 gens（上半部，約 ½ 長度）≈ 兩部機 2–3 h；pair 數 ~100–200。

## 3c. 重要發現（12/1 00:45 ET）：bonA 本身已經係「腳頂 cut」
- Check `final2/mix_bonA/train_mix.jsonl`（336 pair，87 個 distinct context）。腳頂 = 第一個面積 ≥2× 下一層嘅 layer 之前嗰層（heuristic）。
- **254/336（76%）pair 嘅 rollback prefix 已經去到腳頂或者更高**（prefix max z − 腳頂：0 → 67、+1 → 156、+2/+3 → 31）。原因：rollback 多數喺 tabletop / seat 第一個 overhang 發生。
- Chosen / rejected 喺腳頂之上嘅 brick：median 48 vs 53.5，仍然係由第一粒分岔。
- **結論**：喺腳頂 cut 再 resample，localization 同 bonA 差唔多 → 唔會解決「credit diffuse」。真正新增嘅只有：
  1. **distinct context 多咗**（87 → ~275，每個 build 一個 cut）→ 減少 memorize（diagnosis thread 話主因之一）
  2. Sibling 完全 on-policy
- 要真正 localize，要做 **多層 cut + 短 segment**：每個 build 喺上半部每一層都 cut，pair 只比較「下一層」，label 用由嗰層之後 MC rollout（每個 segment ≥4 次）估 value（= VinePPO / TreeRPO / Math-Shepherd）。成本 ~4–8× → 趕唔切 freeze。
- 另外：instability 通常只係 ~6 粒 brick（diagnosis thread），stability signal 最 localized 嘅做法已經係 prefix-DPO（rollback 點），唔需要 layer-cut。

## 3b. 詳細 failure modes（Ivan 要求：諗晒所有會令佢唔 work 嘅嘢）

### Idea 1：layer-cut
| # | Failure mode | 點解會發生 | 點 check / 點減 |
|---|---|---|---|
| 1 | **腳「啱」但其實已經鎖死上面** | VLM 話腳啱，但 footprint / 高度 / 腳位已經令上面冇得砌啱（例如 4 隻腳太近、太矮） | Pilot 睇 F yield per cut；yield = 0 嘅 cut 拎 render 睇係咪 footprint 問題；fallback cut 低一層 |
| 2 | **Sibling 冇 diversity** | 同一 prefix sample 6 次，policy mode collapse（已知 template collapse）→ 6 個幾乎一樣 → 冇 F 或冇對比 | Pilot 計 sibling 兩兩 Jaccard；太高就加 temperature 或 N |
| 3 | **Policy 嘅 mode 就係錯嘅上半部** | Odd patterns（stack-to-ceiling、repeated layers）係 ep2 本身嘅 mode → resample 都係重複同一種錯 | 同 #2；如果 F rate 唔高過 BoN baseline 就停 |
| 4 | **Pair 被 runaway 主導 → 學「早啲停」** | Rejected 多數係 L（runaway / 冇 EOS），DPO 最易學嘅係 length，唔係形狀 → 重演 ep4 blocky | 報 \|y_w\|−\|y_l\| + type 比例；L pair ≤ 1/3；有 S/G 對照 arm |
| 5 | **DeepSeek label noise 先係真問題** | Held-out .58 可能係因為 F/R 界線本身嘈（同一 build 兩次判唔同），唔係 credit diffuse；layer-cut 會繼承同一 noise | Pilot 對 20 個 sample 判兩次，量 self-agreement；< 80% 就要 both-orders 一致先入 pair |
| 6 | **Cut 定位錯** | 單一 isometric render 睇唔到下層；DeepSeek 對 layer index 數錯 | 逐層 text grid + render；同固定 3-cut fallback 比 |
| 7 | **Pair 太少 → 一樣 memorize** | ~60–110 pair，比 bonA 更少 | 混入 bonA 做 mix arm；報 held-out pair acc |
| 8 | **Caption 重疊** | Cut 全部嚟自 BoN 嗰 245 條 train caption → 冇新 caption，generalize 唔到新物件 | 同 bonA 一樣 80/20 caption split 報 held-out |
| 9 | **Eval power 唔夠** | n=131、single seed，要 ~+10pp 先 significant；小 arm 好可能 n.s. | 預先講明 claim = 「held-out pair acc 有冇升」+ Stable@1 descriptive |
| 10 | **Train/test context 唔同** | Train 時 prompt 有長 prefix；test 由零開始 generate | Prefix-DPO（.443→.618）已證明呢種 transfer work，風險低 |
| 11 | **搶 GPU** | bonA 系列 queue 仲排緊；layer-cut 會擠走 bonAnoE6 / x15 之類 | 先跑 pilot（30 min，一部機）再決定 |
| 12 | **Goodhart** | Pair 用 DeepSeek F 揀，eval 再用 DeepSeek 就自己打分自己 | Headline 用 Stable@1 + DINO/IoU + DSG judge |

### Idea 2：FIM infill
| # | Failure mode | 點解 |
|---|---|---|
| 1 | **Task 太易，學唔到 caption** | 上面 layers 嘅絕對 z 已經講咗腳幾高、underside 已經講咗腳喺邊 → model 只係「喺角落砌柱」，唔需要理解 caption |
| 2 | **OOD：model 自己嘅上半部** | FIM 用 GT train；但 repair 時餵嘅係 model 自己（可能奇怪、浮空）嘅上半部 → 填出嚟嘅腳唔可靠 |
| 3 | **上半部已經跟錯腳** | 腳錯嘅 build，上面通常亦跟住錯腳嘅位置砌 → 保留上面 = 保留錯 |
| 4 | **Off-policy chosen** | Infill 出嚟嘅 chosen 唔係 L2R policy 會 sample 到嘅 → logp 好低，DPO 會推低 chosen logp（同 LLM repair、GT-copy 一樣問題） |
| 5 | **1B LoRA 學 FIM 慢** | FIM 論文：fine-tune 學 FIM 遠差過 pretrain 學 |
| 6 | **L2R 退步** | Mix 比例錯 → Stable@1 跌 |
| 7 | **Sentinel 學唔到** | 加新 special token 但 LoRA 唔 train embedding |
| 8 | **冇 physics guard** | 新 sampler 冇 rollback / collision check → 大量 unstable / collision |

**結論唔變**：Idea 1 有 failure mode 但大部分 pilot 20 cuts 就 check 到（#1–#6），成本 ~30 min GPU。Idea 2 嘅 #1、#3、#4 係設計層面問題，未有好解法之前唔應該開。

## 4. 建議
1. **Freeze 前：做 Idea 1（layer-cut），一個 arm + 一個 mix arm**，先過 20-cut pilot gate。Code 改動細（新 cut finder + 新 prefix pool），其他 reuse BoN pipeline。Poster 故事順：physics cut（prefix-DPO）→ semantic cut（layer-cut）= 兩種 localized branching。
2. **Idea 2 寫入 poster「Future work」**：「FIM-style legs infill as a model-based repair to create localized preference pairs」，cite Bavarian et al. + Step-DPO。
3. 如果 pilot gate 唔過（F yield 唔高過 rollback-prefix BoN）→ 停，寫做 negative result，資源返去 bonA 系列。

## 5. Papers
- Step-DPO（Lai et al. 2024）：https://arxiv.org/abs/2406.18629
- Full-Step-DPO（2025）：https://arxiv.org/abs/2502.14356
- SVPO, Step-level Value Preference Optimization（Chen et al. 2024）：https://arxiv.org/abs/2406.10858
- TreeRPO（2025）：https://arxiv.org/abs/2506.05183
- TreeRL（Hou et al., ACL 2025）：https://arxiv.org/abs/2506.11902
- VinePPO（Kazemnejad et al., ICML 2025）：https://arxiv.org/abs/2410.01679
- Math-Shepherd（Wang et al. 2023）：https://arxiv.org/abs/2312.08935
- Token-level DPO / "From r to Q*"（Rafailov et al. 2024）：https://arxiv.org/abs/2404.12358
- FIM（Bavarian et al. 2022）：https://arxiv.org/abs/2207.14255
- ILM, Enabling LMs to Fill in the Blanks（Donahue et al. 2020）：https://arxiv.org/abs/2005.05339
- InCoder（Fried et al. 2022，causal-masking infill）：https://arxiv.org/abs/2204.05999
- BrickGPT（Pun et al. 2025）：https://arxiv.org/abs/2505.05469

---

## 6. 3 日可行方案（12/1 00:50 ET，Ivan：「諗一個 work 到嘅方案」）

### 6.1 由已知失敗推返出嚟嘅設計原則
| 已知 | 來源 | 原則 |
|---|---|---|
| prefix-DPO work（ep2 .443 → ep4 .618） | 11/30 results | 喺錯嘅位分岔 + chosen 有一致方向 → work |
| bonA 唔 work：87 context、~400 sequence 重用、train .92 / held-out .58 | diagnosis thread | **要好多 distinct context，sequence 唔好重用** |
| Chosen/rejected 由第 0 粒分岔（Jaccard .04），真正錯只係 ~6 粒（86% floating），signal ~1% | diagnosis thread | **pair 嘅差異要只係嗰幾粒錯 brick** |
| bonA 只學到表面統計（細磚少、矮、短），floating .511 冇變 | diagnosis thread | 要直接針對 floating |
| prefix-DPO 越 train caption fidelity 越跌（DSG .804 → .722） | DSG thread | chosen 要貼近 model 自己嘅 output，唔好推佢去「另一個 build」 |
| Rollback-Free（per-brick physics reward）validity .99；DSO（simulator label DPO）85→99% | related work | **per-brick / 局部 credit 先係 work 嘅方向** |

### 6.2 主方案 A：Minimal-edit「刪 floating」pair（per-brick credit）
- **Pair**：攞 model 自己 gen 嘅 unstable build（on-policy）。
  - rejected = 原本 sequence
  - chosen = **同一條 sequence，只係刪走 floating component**（Gurobi / connectivity flag 嘅 brick + 佢上面靠住佢嘅 brick）
  - 兩邊其餘 brick 一模一樣、次序一樣 → **差異只喺 ~6 粒 brick**（= RLHF-V 嘅 correctional pair、Token-level DPO 嘅 localized credit）
- **Filter**：刪走 ≤ 15% brick；chosen Gurobi tol0 stable；chosen 仲有 EOS。
- **Context 數**：每個 unstable sample 一個 pair，唔重用。
  - 即刻有：BoN 646 個 unstable sample（`floating_idx`、per-brick stress 已經 log 咗，**0 GPU**）
  - 再加：ep2 喺**新 train caption** sample（StableText2Brick table/chair 唔止 397 條）→ 目標 1000+ distinct context。唔使 DeepSeek judge，淨係用 Gurobi。
- **點解應該 work**：
  - 直接打 floating（.511 嘅主因）
  - Chosen ≈ model 自己嘅 build → 唔會推走 caption fidelity（避開 DSG 下跌）
  - Context 多 → 唔易 memorize
- **Variant A-mask**（如果夠時間）：DPO loss 只計差異 brick 嘅 token（Mask-DPO / Focused-DPO 做法）。要 override TRL `DPOTrainer` 嘅 logp 計法（~50 行）。

### 6.3 Arm B：Ivan 嘅 layer-cut（多 context 版本，shape）
- 喺 ~275 個腳啱 build（F + R 淨係上面錯 + X）嘅腳頂 cut，N=4 resample。
- 兩個用途：
  1. Unstable sibling → 再用 A 嘅刪 floating 方法出 pair（更多 context）
  2. Shape pair（F vs R/X，兩邊都 stable）→ 做獨立 arm，claim =「context 多咗有冇幫 shape」
- 第二部機做，唔阻 A。

### 6.4 唔揀嘅選項
- **Per-brick reward RL（GRPO / PPO，Rollback-Free 做法）**：效果最好，但我哋冇 RL infra，3 日寫唔切加 debug 唔切 → future work。
- **FIM 填腳**：見 §3，future work。
- **再加 bonA epoch / 更多 BoN**：diagnosis 已經證明問題係 pair 結構，唔係數量。

### 6.5 時間表（ET）
| 時間 | East | West | CPU（cloud） |
|---|---|---|---|
| Tue 12/1 01:00–03:00 | BoN eval 跑緊 | BoN eval 跑緊 | 寫 `edit_pairs.py`，由 646 個 BoN unstable sample 出 A-pilot pairs + stats |
| Tue 03:00–06:00 | train **A-pilot**（ep2 init，同 bonA 一樣 step）→ eval 131 | 開始 on-policy sample 新 caption（ep2，~1000 個）| layer-cut pool（腳頂 heuristic） |
| Tue 白天 | A-pilot eval → **Gate 1**：floating rate 跌 ≥ 5pp 或 Stable@1 ≥ ep2 + 5pp | sampling 繼續 → Gurobi | 寫 A-mask loss |
| Tue 夜 | train **A-full**（1000+ pairs）+ **A-mask** | layer-cut sampling（Arm B） | |
| Wed 12/2 | eval A-full / A-mask（131 + DSG + floating） | train + eval Arm B | |
| Wed 夜 | 如果 A work：**round 2**（用 A model 再 sample → 新 pairs，iterative DPO） | 第二 seed | |
| Thu 12/3 | 最後 eval；18:00 最後 GPU job；23:59 freeze | | |

### 6.6 成功標準（預先講定）
- Primary：floating rate（現 .511）+ Stable@1（n=131，McNemar vs ep2）
- 必須報：DSG caption fidelity、brick 數 / GT、height、細磚比例（睇有冇又係表面 shortcut）
- Held-out pair acc（80/20 caption split）≥ .75（bonA .58–.62）

### 6.7 Risks
- **刪 brick shortcut**：model 可能學「少放 overhang」→ 又變矮、變 blocky。監察 brick 數、overhang 比例；如果出事，加 chosen NLL（RPO）。
- **Floating component 太大**（成塊檯面浮）→ filter 15% 擋住；呢啲 case 冇 pair。
- **14% 唔係 floating 嘅 physics fail**：刪 brick 解決唔到 → 跳過，交返 prefix-DPO。
- **Budget**：A ~20 box-hour（~$25），B ~10 box-hour（~$12）。要再 check 剩幾多 credit。

### 6.8 Papers（新加）
- RLHF-V（correctional fine-grained feedback → dense DPO）：https://arxiv.org/abs/2312.00849
- Mask-DPO（只計相關 sentence 嘅 loss，ICLR 2025）：https://arxiv.org/abs/2503.02846
- Focused-DPO（集中喺 error-prone point，ACL Findings 2025）：https://arxiv.org/abs/2502.11475
- TIS-DPO（token-level importance weight，ICLR 2025）：https://arxiv.org/abs/2410.04350
- Rollback-Free Stable Brick（per-brick physics reward RL）：https://arxiv.org/abs/2605.06947
- DSO（simulator stability label → DPO / DRO）：https://arxiv.org/abs/2503.22677

### 6.9 更新（12/1 00:50 ET）：bonA DSG 升返 + A-pilot data 已 check
- DSG thread：bonA_ep2 DSG **.837**（ep2 .782，p=.06；ep4 .754，p<.001；SFT .849 n.s.），Stable@1 .420 ≈ ep2 .443。→ bonA 修補咗 caption fidelity，冇學到 stability。Caveat：pair filter 同 DSG 都用 deepseek-flash（自己評自己）。
- → 方案 A 改為 **init / ref = bonA_ep2**：bonA 負責 fidelity，A 負責 floating。Arm：`bonA→A`，對照 `ep2→A`。
- BoN sample 檢查（1089 unique，S3 `bon/ep2/sync_*`）：unstable 686，有 floating 591；floating median **2 粒**（IQR 1–4）；**全部喺 continuation**（唔使郁 prefix）；590/591 刪除 ≤15%；648 有 EOS；225 caption、238 prefix。Floating brick 多數係 1x1（764）/1x2（490）/2x6（393），相對高度 median .6，只有 14% 喺最頂層。
- **Arm C（最平，最先跑）：ep4 + bonA pairs**（init / ref = prefix ep4，用 bonA 336 pairs，同 bonA 一樣 step）。0 新 data，~1 h train + ~1.5 h eval。目標：保住 ep4 嘅 Stable@1 .618，同時 DSG 升返。注意 BoN pair 係 ep2 sample → 對 ep4 係少少 off-policy。
- 新優先次序：C（3 AM 即跑）→ A-pilot（bonA→A 同 ep4→A）→ A-full → B。
- **A-pilot pairs 已砌好（CPU，12/1 01:00 ET）**：`edit_pairs/edit_pairs.py` → `edit_pairs/pilot_pairs.jsonl`（train，165 caption）+ `pilot_pairs_heldout.jsonl`（41 caption）。共 536 pairs、536 條 distinct sequence、206 caption。刪除 = 整個 ungrounded component（`floating_idx` 唔齊，只標部分 brick，所以自己用 stud-overlap BFS 計）；median 刪 3 粒（2% build），q75 6 粒。第一個差異喺 continuation 19% 位置，之後兩邊只差被刪嘅 brick。**未做**：chosen Gurobi tol0 check（要喺 box 跑），未入 train。

---

## 7. Ivan 嘅兩個候選（12/1 00:48 ET）：BoN 全 set + iterative（左腳踏右腳）
等 noE / noE×2 嘅 DSG + Stable@1（~1:00–1:30 AM ET）先決定。

### 7.1 關鍵：一次 sampling，兩種 pair
同一批 on-policy sample 可以**同時**出：
- **BoN pair**（DeepSeek F/R/X judge）→ 負責 fidelity（bonA 效果）
- **Edit pair**（刪 floating，§6.2）→ 負責 stability
所以 D / E 同方案 A 唔衝突，係共用 sampling run。

### 7.2 Arm D：BoN 擴到全 set（多 context、唔好咁近）
- 而家：245 個 first-GG prefix（+45 rem），87 個 context 入 pair。
- 擴法：**新 caption**（StableText2Brick train table/chair，扣走 131 eval uid 同已用嘅 397），**prefix = 空**（`bon_sample.py` 已支援空 prefix），每條 caption N=4，一條 caption 只用一組 → context 唔近、唔重用。
- 實測速度（BoN ep2 log）：每 sample 平均 55 s（median 40 s），每 build median 74 粒新 brick。由零開始 ~100 粒 → 估 ~70 s/sample。
- 成本（兩部機 ~7 worker）：
  | 新 caption 數 | samples | worker-h | wall | box-h | EC2 $ | DeepSeek judge |
  |---|---|---|---|---|---|---|
  | 300 | 1200 | ~23 | ~3.5 h | ~7 | ~$8 | ~1 h，<$2 |
  | 500 | 2000 | ~39 | ~5.5 h | ~11 | ~$13 | ~1.5 h，<$3 |
- 預計 pair：BoN（同 bonA 比例 ~0.3/sample）~400–600 + edit（~50% unstable、~80% 有 floating）~800。

### 7.3 Arm E：Iterative DPO（左腳踏右腳）
- Round 2 sampler = round 1 最好嘅 model（bonA / C=ep4+bonA / A），init = ref = 嗰個 model（fresh LoRA）。
- 其實 **D 用 bonA 做 sampler 就已經係 E 嘅 round 2**（on-policy + 新 caption）→ 合併做一個 run。
- 每 round：sampling ~4–5.5 h + judge ~1.5 h + train ~1 h + eval 131 ~1.5 h ≈ **9 h**。3 日最多 2 round。

### 7.4 合併時間表（如果 DSG 結果撐到）
| 時間（ET） | 做咩 |
|---|---|
| Tue 01:30 | 睇 noE / noE×2 結果 → 揀 sampler（bonA 或 ep4） |
| Tue 03:00 | boxes 得閒：East 跑 **C（ep4+bonA）** train+eval；West 開始 **D/E sampling**（500 新 caption，sampler = bonA） |
| Tue 05:00 | East：A-pilot（bonA→edit pilot pairs，536 對）train+eval；之後加入 sampling |
| Tue 下晝 | Sampling 完 → judge（cloud DeepSeek）+ edit pairs + Gurobi check |
| Tue 夜 | Round 2 train：`R2_bon`、`R2_bon+edit`（init/ref = sampler model） |
| Wed 白天 | Eval 131 + DSG + floating；揀最好 |
| Wed 夜–Thu | Round 3（再一次 sampling 由最好 model）或者第二 seed；Thu 18:00 最後 GPU |

### 7.5 要注意
- **Harvest once**：sampling 全 log（全部 candidate、seed、Gurobi、per-brick stress）→ 之後新 pair type 唔使再 sample。
- **自己評自己**：BoN pair 同 DSG 都用 deepseek-flash → round 2 之後一定要換第二個 VLM 或者 Ivan 手標 60–100 個。
- **新 caption 冇 rollback prefix**：由零 sample，pair 由第 0 粒分岔（bonA 嘅 credit 問題仍然存在）→ 所以要靠 edit pair 補 stability。
- **Budget**：D/E 一 round ~$13 + C ~$4 + A ~$5 ≈ $22/round。要同 controller 對數。
- **更新（BoN thread 實測，01:00 ET）**：train split 有 table 7,089 + chair 5,294 個。由零 sample 估 ~30 prompt/h/box → **500 caption ≈ 8 h wall（兩部機）≈ $20，~600 BoN pairs；1000 caption ≈ 17 h ≈ $40**。比 §7.2 我嘅估計慢 ~45%，以呢個為準。由零 sample 嘅 pair yield 未量 → 先跑 **50-caption pilot（~1 h，一部機）**。

---

## 8. 修訂方案（12/1 01:10 ET，Ivan 決定 + red team）— **以呢節為準，取代 §6.5 / §7.4**
Ivan 決定：(1) 做 fresh test set；(2) 驗證 DSG（第二個 VLM + double-score noise + Ivan 盲標 60 對）；(3) **唔再用 ep4 做 base / ref**（C 同所有 ep4-init arm 取消）。
Red team（`notes/redteam_plans_20261201.md`）+ diagnosis：stability arm 一定要 local pair；A 要加 length-matched control + chosen-NLL；held-out pair acc 做 gate；唔做 D-full / E / B。

### 8.1 Arms
| Arm | Init / ref | Pairs | 目的 |
|---|---|---|---|
| **A** | ep2 | edit pairs（刪 floating）536（train 426 / held 110），rpo_alpha=1.0 | 主 stability arm |
| **A-ctrl** | ep2 | 同一批 rejected，chosen = 刪**同樣數量**隨機非 floating brick（`edit_pairs/control_pairs.py`），rpo_alpha=1.0 | 拆 length / 刪嘢 shortcut |
| A-noNLL（有時間先做） | ep2 | 同 A，冇 rpo | NLL ablation |
| ~~C、E、B、D-full~~ | — | — | 取消（ep4 base / credit 結構 / 時間） |
- bonA 做 base：等 DSG 驗證結果先決定（如果第二 VLM + 盲標都撐 bonA，加 `bonA→A`）。
- Gate（train 完幾分鐘）：caption-disjoint held-out pair acc ≥ .70 先 eval；A 要明顯高過 A-ctrl。
- 監察：floating rate、Stable@1（tol0 + tol1e-6）、bricks/build、height、overhang 數、DSG。

### 8.2 Code（已 ready，CPU）
- `edit_pairs/edit_pairs.py`、`pilot_pairs.jsonl`（426）、`pilot_pairs_heldout.jsonl`（110）
- `edit_pairs/control_pairs.py`、`pilot_ctrl.jsonl`（426）、`pilot_ctrl_heldout.jsonl`（110）
- `src/brickrl/train_dpo.py` 加咗 `--rpo_alpha`（TRL `DPOConfig.rpo_alpha`）。Box 上嘅 copy 要同步。
- 未做：A chosen 嘅 Gurobi tol0 check（box 上跑，唔 stable 嘅剔走）。

### 8.3 時間表（ET）
| 時間 | East | West | 0 GPU |
|---|---|---|---|
| Tue 03:00 | Gurobi check A chosen → train **A** → held-out pair acc gate | 整 **fresh test set**（≥150 從未用過嘅 caption，寫死 + hash）；之後 50-caption from-scratch pilot（ep2，只出 A-type pair） | DSG 驗證（第二 VLM、double-score、Ivan 盲標 60 對） |
| Tue 06:00 | train **A-ctrl** → gate | pilot sampling 繼續 | |
| Tue 白天 | A / A-ctrl eval（131 dev） | | |
| Tue 夜 | 如果 A > A-ctrl：overnight sample ~300 新 caption（ep2）→ A-full pairs | | |
| Wed | train + eval A-full（dev）；A-noNLL；開始寫 poster | | |
| Thu 12:00 | 停 train | | |
| Thu 下晝 | **fresh test 一次過 eval 最終 3–4 個 model**（SFT / ep2 / ep4 做報告用 / 最好 A arm，或 bonA 如果 DSG 驗證過）→ 23:59 freeze | | |
- ep4 仍然可以喺 fresh test **做報告數字**（主結果），只係唔再做 base。
- 未決定：red team #3 建議第二 seed 重做 ep2→ep4（~2.5 box-h），補主 claim 嘅 single-seed 弱點。

### 8.4 Fresh test set（已整好，12/1 01:18 ET）
- `fresh_test/fresh_test_200.jsonl`（East 原件：`~/brickgpt-project/data/fresh_test_200.jsonl`），sha256 `173e78341f20869cc28cab69d50fed195dae24b9ea3564d6058fb1b7bf9977c2`；script `fresh_test/make_fresh_test.py`。
- 來源：StableText2Brick **test split**（SFT 冇見過）。Table/chair 共 1414 object，扣走 eval_dataset 250 個 object 後剩 1283。我哋所有 data/*.jsonl（harvest、BoN、pairs）全部嚟自 train split → 0 重疊。Near-dup filter（caption 字詞 Jaccard > .8 對 eval）剔 7 條。
- 每個 object 1 個 structure + 1 條 caption；分層 table 122 / chair 78（= 131 比例）；seed 20261201。GT median 112 粒。
- 檢定力：n=200，95% CI ≈ ±7pp（binary p≈.5）；paired McNemar 更敏感。
- 規則：Thu 之前冇人 eval；Thu 只 eval 最終 3–4 個 model 一次，tol0 + tol1e-6 都報。

### 8.5 Caption breadth（Ivan：唔好再喺 300–400 條 caption 重用）
- Train split 仲有 table 7,089 + chair 5,294 個 object，用過嘅得 ~400。
- A-full 規則：**每條 caption sample N=2、最多 1–2 pair**，用新 caption，唔重用。BoN pilot：0.49 edit pair / sample → N=2 ≈ 1 pair / caption。
- 速度：由零 sample ~120 sample/h/box（BoN thread：N=4 ≈ 30 caption/h/box）→ N=2 ≈ 60 caption/h/box。
- 到 Wed 中午估計：一部機 Tue 06:00–Wed 06:00 全日 sample（~1400 caption）+ 另一部 ~8 h（~500）→ **~1500–1900 caption、~1500 pair**，~32 box-h ≈ $39（要同 controller 對 budget）。
- DSG 問題已預先生好：`fresh_test/dsg_questions_fresh200.json`（200/200，未評分）。Thu 評分：`dsg/answer.py dsg_questions_fresh200.json <arm> grid <out>`，voxel views 用 `dsg/views_txt.py <per_sample.jsonl>`。

---

## 9. 加快 harvest / eval（12/1 01:25 ET，Ivan 要求）
### 9.1 而家點解慢（睇咗 box 上 upstream BrickGPT code）
- `_generate_brick_with_logit_masking`：每粒 brick 叫 **10 次** `llm(...)`，每次 `max_new_tokens=1`、**batch = 1**（有 KV cache，但每個 token 都係一次獨立 generate call）。1B model 喺 A10G 上面，時間主要係 Python / kernel launch overhead，唔係計算 → GPU「100%」但其實好多空轉。
- 每個 worker 係獨立 process，各自 load 一份 model；bon_run 預設 3 worker / box。
- 實測：BoN 每 sample 平均 55 s（median 40 s），~74 粒新 brick；由零 sample ~100 粒。Eval 131 ≈ 75 min（一部機，K=3），split 兩部機 ≈ 40 min。

### 9.2 選項（captions/h/box，N=2；baseline 由零 sample ≈ 60 caption/h/box，即 BoN thread 嘅 30/h 喺 N=4）
| # | 做法 | 工程量 | 預期加速 | captions/h/box | 風險 |
|---|---|---|---|---|---|
| a | **N=2**（每條 caption 2 個 sample） | 0 | 2×（對 N=4） | ~60 | 冇 |
| b | **Runaway early stop**：> 1.5×GT 或 height > GT+3 即停（反正 pair 規則會丟） | 10 行 | 1.2–1.3× | ~75 | 冇（記低 stop reason，harvest-once） |
| c | **Worker 3 → 5/6**（GPU mem 而家 ~17/23 GB；每 worker ~2.5 GB；8 CPU） | 0 | 1.3–1.5×（未量） | ~100 | CPU 唔夠就冇用；要 15 min benchmark |
| d | **Gurobi 拆去 CPU pool**（sample 完先 queue 去另一個 process） | 半日 | 1.05–1.15× | ~110 | 細 |
| e | **Batched sampler**（B=16–32，batched logit masking；collision reject 用 attention-mask 遮返嗰 10 個 token，唔使 rollback KV） | 1 日 + 驗證 | **5–10×**（未量） | 300–600 | 高：要證明同 upstream 同分佈（50 prompt stable rate、brick 數一致）先用 |
| f | vLLM | 1–2 日 | 好高 | — | Per-brick collision reject 同 logit masking 要 custom → 唔抵 |
| g | 第 3 / 4 部機（第二個 account ~$150、spot） | 1–2 h setup | +1× / 部 | +60–100 / 部 | 新 account G instance quota 多數係 0，要申請（幾個鐘至幾日）；spot 會被收 |

- **今日即做（0 風險）**：a + b + c → 估 ~100 caption/h/box，兩部機 ~200/h。Tue 06:00 → Wed 06:00 扣 train / eval 時間（~16 GPU-h 用嚟 sample）→ **~1,500–3,000 新 caption**。
- **e 值得一試，但要另開 thread 做，限時**：Tue 寫好，50 prompt 對比 upstream（stable rate、brick 數、height 冇顯著分別）+ 量速度；≥3× 先轉用。成功嘅話 Wed 可以 harvest 5,000+ caption。
- **g**：先喺 console 睇第二個 account 嘅「Running On-Demand G and VT instances」quota；0 嘅話 Wed 之前大機會批唔到，唔好靠佢。

### 9.3 Eval 加速
| 做法 | 131 prompt | 200 prompt（fresh） |
|---|---|---|
| 而家（一部機 K=3） | ~75 min | ~115 min |
| Split 兩部機（已有 eval_peer） | ~40 min | ~60 min |
| + worker 5/6（c） | ~30 min | ~45 min |
| + runaway cap（b，eval 要同之前一致：**唔可以**改 eval 嘅 max_bricks，否則數字唔可比） | — | — |
| + batched sampler（e） | ~8–15 min | ~12–20 min |
- Eval 用 batched sampler 之前，要用 ep2 喺 131 重跑一次確認 Stable@1 同舊數一致（±3pp），否則所有舊數唔可比。

### 9.4 harvest2 規則（reviewer 12/1 01:40 ET）
- **Leak**：pool_new_captions 有 122 個 prefix 同 fresh_test / eval 嘅 caption 或者 GT 完全一樣 → pair 階段剔走 `notes/speedup_review/pool_leak_drop_prefix_ids.txt`（harvest 唔使停）。
- **Truncated build**：edit pair / S pair 嘅 rejected 只用 `stop_reason=="eos"`（height / cap 截斷嘅 build 唔算真 unstable）。報 stable / length / runaway 要按 stop_reason 分開。
- L pair 而家係截斷版（短過舊 BoN L pair），唔好同舊 L pair 混。

### 9.5 Benchmark 實測（12/1 06:43Z，h2ep2，ep2 sampler，N=2，fp32）
| Box | Workers | 時間 | samples | samples/h | captions/h | stop: eos / height / cap |
|---|---|---|---|---|---|---|
| East | 3 | 18 min | 55 | 180 | 90 | 37 / 16 / 2 |
| West | 4 | 17 min | 49 | 169 | 85 | 44 / 3 / 2 |
- 4 worker 冇快過 3 worker（每 sample 平均 69 s vs 44 s）→ GPU 已經飽，加 worker 冇用；6 worker 會 OOM（fp32 每 worker ~4.9 GB）。
- Early stop：19/104（18%）因為太高停，4 個撞 cap。停嗰陣 median ~31 s；撞 cap 嘅要 126–144 s → 粗估每個被停嘅 sample 慳 ~90 s，平均每 sample 慳 ~15 s（~25%）。樣本細，未精確。
- 兩部機合共 ~175 caption/h（舊 N=4 估 30/h/box → 而家 ~3×，主要嚟自 N=2 + early stop）。
- Edit pair 產出：eos sample 入面 ~30% 有 floating → ~0.45 pair / caption。
- Eval：worker 加唔到速 → 131 仍然 ~75 min（一部機）/ ~40 min（split）；要再快只能靠 fast sampler thread。

## 10. 12/1 06:55Z 狀態 + layer-cut arm 估算（Ivan：edit pair 學唔到「似樣」）
- East：停 harvest，tmux `nw-h2b` train **A**（`edit_pairs/runs/A`）→ **A_ctrl**（ep2 init/ref，lr 2e-4，2 epoch，bs4×ga4，β .1，rpo 1.0，precompute ref logp，bf16 已開；eval_pairs = caption-disjoint held-out → `eval_metrics.json`）。West 繼續 harvest（K=4）。
- **Layer-cut（shape arm）估算**：
  - 來源：harvest2 由新 caption 出嘅 eos build；腳頂 = 面積跳 ≥2× 嘅 layer 之前（deterministic）。
  - 每個 cut 重 gen 上半部 N=4（只 gen ~½ build → 估 ~350 sample/h/box → ~90 cut/h/box）。
  - 排序：Gurobi stable 先過 gate，再用 DSG 分；pair = 最高 DSG stable vs 最低 DSG（margin ≥ 0.2）或 unstable。
  - 400 cut ≈ 4.5 h 一部機 + DSG 1,600 call（~$0.6，~30 min）+ train 30 min + eval 75 min → Tue 夜 / Wed 做得切。
  - 風險：用 DSG 揀 pair 又用 DSG 評 → Goodhart，eval 一定要第二個 judge / 盲標；chosen / rejected 喺 cut 後仍然全部唔同（~50 粒），credit 好過 bonA 有限，但 context 多好多。

### 10.1 Harvest batch 1 結果（h2ep2，ep2 sampler，新 train caption，12/1 07:00Z）
- 139 samples / 71 captions（扣 leak）。Stable@1（eos 且 Gurobi tol0 stable；early-stop 當 fail）= **62/139 = .446**；每 caption 第一個 sample = 33/71 = .465（eval set ep2 = .443）。
- DSG（grid，deepseek-flash，$0.04）：ep2 **.750** vs 同 caption GT **.946**（差 −.196，95% CI [−.26, −.13]）。eos only .801；early-stopped .57。
- Stable build DSG .777 < unstable .833 → stable 同 fidelity 有 trade-off。
- 「好 build」（stable + DSG ≥ .8）= 42/139（30%）。
- Fast sampler（exact match 4/4，~2×/worker）已經用喺 West harvest（06:58Z，`--fast`）。
- A training：54 steps，~15 min / arm。

### 10.2 A-pilot gate 結果（12/1 07:32Z）— **FAIL**
| | held-out pair acc | eval chosen reward | cross test：implicit reward 偏好 FD（刪 floating）多過 RD（隨機刪同數） | raw logp FD>RD |
|---|---|---|---|---|
| ref（ep2） | — | — | — | .918 |
| **A** | .973 | −9.94（chosen logp 跌 ~99 nats） | **.264**（29/110，p≈1） | .964 |
| **A_ctrl** | **1.000** | −6.62 | .145 | .909 |
- A_ctrl（隨機刪）held-out acc 仲高過 A → 呢個 pair 格式主要學「刪嘢 / 短啲」shortcut（red team §5 預測咗）。
- Cross test：A 嘅 implicit reward 反而偏好隨機刪版本（.26），只係 raw logp 由 .918 → .964 少少升（floating brick 本身 ref 已經低機率）。
- Likelihood displacement：A chosen 同 FD/RD 都跌 ~90 nats（rpo 1.0 都擋唔住）。
- → **唔做 dev131 eval**。A-full 唔應該照現格式做。
- 可能嘅修正（A2，未做）：**同長度 local pair**：prompt = 去到第一粒 floating brick 之前；chosen = 原 sequence 跳過 floating component 之後嘅下一粒 brick（1 粒）；rejected = 嗰粒 floating brick（1 粒）。兩邊一樣長 → 冇 length shortcut，credit 100% 喺嗰粒。Control：同位置換隨機 grounded brick。風險：舊 local_m5（.389）弱過 prefix（.443）。
