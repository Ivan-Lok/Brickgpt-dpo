# DPO 方案檢查 + 驗證計劃（2026-11-28）

> 目的：(1) 講清楚成個 plan；(2) 上次 synthetic DPO check 發生咩事；(3) 個 idea 係咪 sound；(4) 用平嘅 test 先證明 DPO 會 transfer，先再燒錢跑 full run。
> 冇郁 EC2。所有數字來源：`EXPERIMENT_LOG.md`、midway thread 嘅 Kaggle log、BrickGPT source（`brickgpt/models/brickgpt.py`，commit 9c53c7c）。

---

## TL;DR

- **上次唔係 DPO 本身壞咗**：第一次係 **precision bug crash**（已修），之後 loss 0.693→0.50、`rewards/accuracies`=1.0，code path 係 work 嘅。
- **但嗰個 check 根本答唔到「會唔會 transfer」**：synthetic rejected（成堆 brick 擺上半空）係 OOD，ref model 本身已經大幅偏好 chosen（logp −45 vs −92），所以 accuracy 1.0 係送分。佢只係證明「code 行得通」，唔係證明「idea 有效」。
- **有一個 warning sign 要認真睇**：load check 5 個 build 入面 3 個變短（mean ≈ −30%）。n=5 係 noise，但同 DPO 已知嘅 **likelihood displacement / shortcut**（build 縮細就自然穩）方向一致。
- **Idea 本身合理**，BrickDPO（F25）喺 car 上 regenerations 9.24→3.92，係正面證據。但有 4 個真 risk（見 §4），最大嗰個係 **credit assignment**：BrickGPT 標記嘅「first unstable brick」唔一定係 culprit。
- **建議**：跑真 pilot 之前，行 **Gate 0–5**（§5）。全部加埋 ≈ 2–3 GPU-h ≈ **$3–4**。每個 gate 唔過就停，唔好直接上 250-prompt eval。

---

## 1. End-to-end plan（一頁睇晒）

```
captions (train split, stratified)          select_captions.py
   │
   ▼
π_SFT = BrickGPT, RS on + RB on + Gurobi    rollback_logger.py   (team 寫)
   │  每次 rollback 記低：P（保留嘅 prefix）, y_l（被刪走嘅 bricks）
   │  之後由 P 再 generate，最終 stable 嘅 continuation = y_w
   ▼
pairs (x = caption ⊕ P, y_w ≻ y_l)          build_pairs.py       (team 寫)
   │  IoU shape filter δ=0.05、每 caption cap 3 pairs
   │  3 個 format：
   │   • DPO-seq    ：full stable build vs full unstable build（同 caption 獨立 sample）
   │   • DPO-prefix ：P ⊕ 成段 y_w vs P ⊕ 成段 y_l（= BrickDPO）
   │   • DPO-local  ：P ⊕ 頭 m 粒 y_w vs P ⊕ 頭 m 粒 y_l，冇 EOS（main method, m=5）
   ▼
train_dpo.py：fresh LoRA(r32, q/v) over π_SFT，π_ref = adapter-off = π_SFT，β=0.1
   ▼
eval：250 eval prompts，RS on、RB OFF → Stable@1（主 metric）
      + RB on → rollbacks/build、s/build；+ brick count / height / 1×1 share / IoU / CLIP（RQ4 shortcut）
```

**核心假設（一句）**：rollback 係 test-time 嘅 search；如果將「solver 話唔穩嘅 continuation」同「之後穩嘅 continuation」做 preference pair，DPO 可以將呢個 search **distill 返入 policy**，令佢一次過（rollback off）就出穩嘅 build。

---

## 2. 上次 synthetic DPO check 實際發生咩事

| 時間 (11/20) | 事件 | 原因 | 狀態 |
|---|---|---|---|
| 1st run | `trainer.train()` 喺 `accelerator.backward` crash | Notebook 版 `pick_precision()` 用 `torch.cuda.is_bf16_supported()`，**T4 會報 True（emulation）**→ 開 bf16/fp16 → TRL chunked-logprob 要 sm80 | ✅ 已修：project 版用 compute capability ≥ 8 先 bf16，T4 用 fp32。**Notebook cell 仲係舊 logic**，唔好再用嗰個 cell |
| 2nd run | seq: loss 0.693→0.50, acc 1.0, margin ~0.45 | 正常 | ✅ pipeline work |
| | `rewards/chosen` ≈ 0、`rewards/rejected` ≈ −0.45 | DPO 主要靠**推低 rejected**，chosen 冇升 | ⚠ 典型 DPO 行為，真 data 要監察 |
| | `logps/chosen` −45 vs `logps/rejected` −92（step 0 已經咁） | Synthetic rejected 係 OOD，ref 已經識分 | ⚠ **所以呢個 check 冇 information 講 transfer** |
| | seq == prefix 條 curve 完全重疊 | Shared prefix 喺 margin 抵消，數學上應該咁 | ✅ 反而證明 masking 啱 |
| Load check | DPO-local adapter merge → BrickGPT generate，4/5 builds differ | Adapter 有生效 | ✅ |
| | Brick count：93→75, 45→30, 76→102, 61→61, 279→125 | n=5，sign test p≈0.6 | ⚠ **noise，但方向同 shortcut risk 一致** |

**診斷結論**
1. 「唔 work」嘅感覺 = (a) 第一次 crash、(b) builds 縮細、(c) 冇任何證據話 DPO 改善到 stability。
2. (a) 係 bug，已修。(b)(c) 唔係 bug，係**呢個 check 嘅 design 本身答唔到呢條問題**。
3. 另外發現一個 **lr 隱憂**：real default lr = 5e-6，但 LoRA（α/r = 16/32 = 0.5，只 q/v）用 5e-6、~60 steps（1k pairs / bs16）可能**根本郁唔到**。Synthetic 要用 5e-5 先見到 loss 跌。如果 pilot 用 5e-6 出「DPO 冇效果」，可能只係 underfit。→ Gate 3 做 lr sweep。

---

## 3. 個 idea sound 唔 sound？

**支持**
- BrickDPO（F25，car only，3.4k pairs）用同一種 rollback-prefix DPO，**regenerations 9.24→3.92（−58%）**。即係「policy 學到避開會觸發 rollback 嘅 brick」呢樣嘢喺 1B model 上有人做到過。
- Pair 係 on-policy（y_w、y_l 都由 π_SFT 出），DPO 對 on-policy pairs 最穩陣。
- 由 BrickGPT source 確認：rollback = 「刪走 first unstable brick 同之後所有 bricks，repeat 到 P stable 為止」（`_remove_all_bricks_after_first_unstable_brick`）。所以 **P 一定 stable**，y_l 一定有問題，label 清楚。

**唔支持 / 未知**
- BrickDPO 嘅 BS_mean / BS_min **冇變**，同埋 builds 變長（verbosity bias）。即係佢證明到「少 rollback」，**冇證明到 rollback-off 嘅 Stable@1 會升**。呢個正正係我哋要答嘅 gap。
- Stability 係 global physics property；1B model 由 ~1k pairs 學唔學到 generalizable 嘅「物理直覺」，冇人知。

**判斷**：idea 值得做，但 **「DPO 會 transfer 到 Stable@1」係 hypothesis，唔係已知**。所以要 gates。

---

## 4. 真 risk（按嚴重程度）

| # | Risk | 點解 | 點 detect | Mitigation |
|---|---|---|---|---|
| R1 | **Credit assignment（DPO-local 最受影響）** | Gurobi 標 unstable 嘅係「第一粒 score≥1 嘅 brick」（按 index）。如果係後面一粒重 brick 壓塌前面嘅 cantilever，**被標嗰粒喺前面，真兇喺後面**。P 截喺被標嗰粒之前，y_l[:m] 可能完全唔包真兇 → pair 冇 signal | **Local-signal rate**（Gate 1）：P ⊕ y_l[:m] 自己係咪已經 unstable？ | 揀 m 時用 local-signal rate；或者 y_l 截到「包含令佢 unstable 嘅最短長度」 |
| R2 | **Likelihood displacement / shortcut** | DPO 推低 y_l 時，prob mass 可能流去 EOS / 細 build / 矮 build。synthetic load check 已經見到少少 | 監察 `logps/chosen` 跌幾多；brick count、height、IoU | Lower lr / higher β；加 SFT term on y_w（TRL 舊版 `rpo_alpha`，1.18 要 check DPOConfig 名）；IoU filter |
| R3 | **Tokenization mismatch** | Inference 用 logit masking，一個 field 一個 token（`2`,`x`,`4`,` (`,…,`)\n`）。Training 將 brick text 重新 `tok()`，BPE 可能 merge 唔同 → train 緊 model 永遠唔會 generate 嘅 token 序列 | Gate 0b（CPU，免費） | 如果 mismatch，pair 要存 generated token ids，唔好重新 tokenize |
| R4 | **Underfit（lr 太細）** | 見 §2 第 3 點 | Gate 3 held-out pair acc ≈ 0.5 且 train loss 都唔郁 | lr sweep {5e-6, 2e-5, 5e-5} |
| R5 | **y_w 定義錯** | 一個 caption 多次 rollback：後面嘅 rollback 可能截入去前面嘅 P（P2 比 P1 短），咁 final build 就唔係以 P1 開頭，P1 冇合法 y_w | Unit test（team 寫）：每對 pair assert `final.startswith(P)` | 冇 y_w 嘅 rollback 就 drop |
| R6 | **Effect 太細測唔到** | Baseline Stable@1 ≈ 22%（A10G n=50）/ 23.2%（T4 n=250）。n=250 paired 大約要 **+7–8pp** 先 significant；n=50 要 ~+15pp | — | Pilot 用 **rollbacks/build**（continuous，power 高好多）做主 signal；final 用 paired McNemar + 同 seed |

---

## 5. 驗證 Gates（平→貴，唔過就停）

> 大前提：所有 pilot 用 **train-split captions**（例如 `captions_pilot.jsonl`），**唔好用 250 個 eval prompts**，避免 leak。

### Gate 0 — Static checks（CPU，$0，~30 min）
| Test | Pass 條件 |
|---|---|
| 0a Prompt 一致 | `train_dpo` 嘅 `prompt_ids` == BrickGPT `_generate_structure` 對同一個 (caption, P) 砌嘅 prompt ids（用 BrickGPT 自己 code path 砌，逐個 id 比） |
| 0b Token 一致（R3） | `tok("2x4 (3,5,0)\n1x2 (0,0,1)\n")` == 逐 field tokenize 再 concat 嘅 ids。任何 mismatch → 停，改存 token ids |
| 0c 冇 truncation | 所有 pair `len(prompt+completion) < max_length`（4096） |
| 0d Format | Local pairs `chosen_eos = rejected_eos = False`；chosen/rejected prompt 完全一樣；y_w ≠ y_l |

### Gate 1 — Pair 質素（CPU + Gurobi，$0）
- 用頭 20–50 個 caption 嘅 rollback log。
- **Pair yield**：pairs/caption（EC2 smoke test 見到 RB on 大約 1 rollback/build，預期 ~1–2 pairs/caption）。
- **Local-signal rate（R1）**：對 m ∈ {1, 5, 20}，計 `P ⊕ y_l[:m]` unstable 嘅比例，同 `P ⊕ y_w[:m]` stable 嘅比例。
  - Pass：m=5 嘅 local-signal rate ≥ **50%**。如果 < 30%，DPO-local m=5 基本係 label noise → 改 m 或者改截法。（呢個係今次最值得先做嘅 test，完全唔使 train。）
- Length gap：mean |y_w| vs |y_l|（prefix format 嘅 length bias 有幾大）。

### Gate 2 — Step-0 sanity + Overfit（GPU ~10 min，~$0.2）
- **Step 0**：loss = **0.693 ± 0.001**，`rewards/chosen` = `rewards/rejected` = **0**（LoRA B init 0 ⇒ policy = ref）。唔係 0 ⇒ ref model 設錯。
- **Overfit 32 對真 pairs**，lr 5e-5，~10 epochs（~80 steps）：
  - Pass：train loss < **0.2**、`rewards/accuracies` ≥ **0.95**、margin > **1.5**。
  - 監察：`logps/chosen` 唔應該跌超過 ~1 nat/brick（R2 早期信號）。
  - 過唔到 ⇒ 係 **bug**（masking / tokenization / truncation），唔係 idea 問題。

### Gate 3 — Held-out pair accuracy（GPU ~1 h，~$1.2）← 「會唔會 generalize」第一個真答案
- 300–500 pairs，**按 caption split 80/20**（同一 caption 唔可以兩邊都有）。
- lr sweep {5e-6, 2e-5, 5e-5}，1–2 epochs，β=0.1。
- 要加 `--eval_pairs` 去 `train_dpo.py`（TRL `eval_dataset`，boilerplate，AI 可以寫，要記入 AI_USE_LOG）。
- **Pass：held-out `rewards/accuracies` ≥ 0.60**（chance = 0.50）且 eval loss < 0.68。
- 附加 baseline：π_SFT 自己 length-normalized logp(y_w) > logp(y_l) 嘅比例（SFT 本身「識唔識」）。
- ≈ 0.50 ⇒ pairs 冇 generalizable signal → **停**，返去 Gate 1 改 pair 定義，唔好上 eval。

### Gate 4 — Behavior pilot（GPU ~1 h，~$1.2）← 「apply 返落 generation 有冇用」
- 50 個 train-split captions（唔係 eval set），π_SFT vs π_DPO（Gate 3 最好嗰個 lr），**同 seed**，3 shards。
- 量：
  1. **RB on → rollbacks/build**（主 signal，同 BrickDPO 可比）
  2. RB off → Stable@1
  3. Brick count、height、1×1 share、IoU to GT（RQ4）
- **Control：shuffled-label DPO**（隨機調轉一半 chosen/rejected，其他一樣）。如果 control 都「改善」，效果唔係嚟自 preference，係 LoRA 亂郁 / build 縮細。
- **Pass（任一）**：rollbacks/build ↓ ≥ **25%**（BrickDPO −58%）或 Stable@1 ↑ ≥ **10pp**；**同時** brick count 喺 SFT 嘅 ±15% 內、IoU 冇跌超過 0.05；control 冇同樣改善。
- 期望值（猜測，冇硬證據）：rollbacks −30–50%；Stable@1 22% → 28–35%。如果 rollbacks 跌但 Stable@1 唔升，同 BrickDPO 一樣，report 照寫，係 finding。

### Gate 4b（optional）— Car-only 對 BrickDPO
- 只用 car captions 跑 Gate 4。如果連 BrickDPO 嘅方向（rollbacks ↓）都 reproduce 唔到，十成係我哋 pipeline 有問題。

### Gate 5 — Full run
- 過晒先做：500 / 1k pairs，3 formats + RFT，250 eval prompts × 2 seeds，paired McNemar + bootstrap CI。

**成本總計（Gate 2–4）**：≈ 2–3 GPU-h on g5.2xlarge ≈ **$3–4**，遠低於一個 full eval（~2 h/250 prompts/model）。

---

## 6. 而家即刻可以做（唔使 EC2）

1. **Gate 0b token test**：只要 tokenizer（Mac 上 `10423-brick` env 已經有 HF access），10 分鐘。
2. **Gate 1 local-signal rate**：等 team 嘅 `rollback_logger.py` 出第一批 log；Gurobi WLS 喺 Mac 已經 work。
3. 喺 `train_dpo.py` 加 `--eval_pairs`、log `logps/chosen` 趨勢（boilerplate）。
4. 寫入 report RQ4 嘅 motivation：synthetic load check 已見 brick count 郁（as motivation，唔係 finding）。

（`rollback_logger.py` / `build_pairs.py` / tests 仍然係 team 寫嘅部分；上面 R1、R5 只係 design hints。）
