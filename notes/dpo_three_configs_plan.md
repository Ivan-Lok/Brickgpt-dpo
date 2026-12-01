# 三個 DPO training setup 計劃（2026-11-28）

> 基於：`train_dpo.py`、`build_pairs.py`、`notes/dpo_validation_plan.md`、EC2 pilot 中期數字（20/42 captions，11:33 PM ET）。
> 未跑任何嘢；所有時間 / 成本係估算，pilot 完（~1:25 AM ET）用 `pair_stats.json` 再校正。

## TL;DR
- **唔使做晒 1092 captions。** 做晒 ≈ 55 GPU-h ≈ $66，而且分散喺 21 個 category，每個得 ~50 captions。
- **建議：只 harvest table + chair 兩個 category，~400 captions → 目標 ~500 pairs。** ≈ 20 h ≈ **$24**。
  - 點解兩個唔係一個：harvest 成本只跟 caption 數，唔跟 category 數；但 eval set 入面 table 80 + chair 51 = **131 個 prompt**（car 得 27 個，power 太低）。
- 三個 variant **用同一批 rollback event**（同一個 `triples.jsonl`），只係 pair format 唔同 → 公平比較。
- 最快見到「training 啱唔啱」：**今晚 ~1:25 AM**（G2 overfit = code 啱）；**Sat 夜**（Gate 3 held-out pair acc = 會唔會 generalize）；**Sun 夜 / Mon 朝**（Stable@1 = 有冇用）。Poster Dec 2 趕得切。
- 全部加埋 ≈ **$50–60**，budget 剩 $250，夠位加 1k pairs 或第二個 seed。

---

## 1. 三個 config 測緊乜

全部由同一個 rollback event（caption, P, y_w, y_l）砌出嚟：

| Variant | Prompt | chosen vs rejected | EOS | 測緊乜（一句） | 主要 risk |
|---|---|---|---|---|---|
| **DPO-seq** | caption only | 成個 final stable build vs P⊕y_l | 有 | 冇 localization 嘅 trajectory-level preference 夠唔夠 | credit assignment 最散；長 completion |
| **DPO-prefix**（= BrickDPO） | caption ⊕ P | 成段 y_w vs 成段 y_l | 有 | 喺 rollback 點 localize，但睇晒成條 suffix | length / verbosity bias（BrickDPO 見過 build 變長） |
| **DPO-local m=5**（main） | caption ⊕ P′ | y_w[:5] vs y_l[:5] | **冇** | 近場 5 粒 brick 嘅 signal 夠唔夠；避開「早停 = 穩」shortcut | local-signal rate 只 ~0.59（G1），~40% pair 可能係 label noise |

- RQ 對應：seq vs prefix = localization 有冇用；prefix vs local = 截短 window 定 full suffix；local 自己 = main method。
- Optional ablation（train 平，eval 貴）：local m ∈ {1, 20}，只喺有錢有時間先做。

## 2. Hyperparameters

**共通（唔郁）**：fresh LoRA r=32, α=16, q_proj+v_proj（同 BrickGPT）；π_ref = π_SFT（adapter off）；β = 0.1；bs 4 × grad_accum 4 = 16；max_length 6144（`build_pairs --max_tokens` 同值）；2 epochs；seed 0；bf16（A10G）。

**唯一按 variant 揀嘅：lr**。三個 variant 每對 pair 嘅 token 數差好遠（local ~50 tokens vs seq ~1,300），同一個 lr 唔公平。

| Step | 做法 |
|---|---|
| lr sweep | {5e-6, 2e-5, 5e-5} × 3 variants = 9 個 run，用 80/20 **按 caption split** |
| 揀 lr 準則 | held-out `rewards/accuracies` 最高；打和揀 `logps/chosen` 跌得少嗰個（R2 displacement） |
| 早停信號 | `logps/chosen` 跌 > ~1 nat/brick → 該 lr 太大 |
| SFT term（rpo_alpha） | 預設 **off**，三個一齊 off。如果三個都見 displacement，先三個一齊開 |

如果 6144 memory test（EC2 thread 跑緊）OOM：seq/prefix 改 bs 2 × ga 8（有效 batch 一樣 16）。

## 3. Data 大細 + harvest

**Yield 估算（pilot 中期）**：2.90 rollbacks/caption × final stable 65% × prefix 一致（R5）~70% ≈ **~1.3 pairs/caption**（cap 3/caption）。1:25 AM 用真 `pair_stats.json` 改。

| 目標 pairs | captions 需要 | Harvest 時間（~20 captions/h，3 shards，1 部 g5.2xlarge） | 成本 |
|---|---|---|---|
| 300（Gate 3 最少） | ~230 | ~12 h | ~$14 |
| **500（建議 main）** | **~400** | **~20 h** | **~$24** |
| 1k | ~770 | ~38 h | ~$46 |

- Category 選擇（ShapeNet id）：table `04379243`、chair `03001627`，由 StableText2Brick **train split**，排除 test objects，一個 object 一條 caption。
- 要新 caption file：`select_captions.py` 而家冇 `--categories` flag，要加（~5 行，等你 OK 先改）。
- Pilot 42 條入面 table/chair 嘅 rollback log 可以直接用，唔使重跑。
- Quota 只夠 1 部 g5.2xlarge（8 vCPU）。想快一倍：而家 request G quota → 16 vCPU，可以兩部並行。

## 4. Training 時間 / 成本（A10G）

Memtest（synthetic）：local 7.6 s/step，seq 13.4 s/step，prefix 12.9 s/step。真 builds 長尾更長，估 ×1.5。

| | Steps（500 pairs×0.8 split, 2 ep, batch 16） | 每 run | 9-run sweep | Final 3 + shuffled control |
|---|---|---|---|---|
| local | ~50 | ~10 min | | |
| prefix / seq | ~50 | ~20 min | ~2.5 h，~$3 | ~1.2 h，~$1.5 |

**Training 好平，貴嘅係 eval**（~29 s/build effective）。

## 5. 點公平比較

1. **同一批 event**：三個 jsonl 由同一個 `triples.jsonl` 砌，train 前 check 三個 file 嘅 (uid, rollback idx) set 一樣；唔一樣就取交集。
2. **同 pair 數**：`--limit N` 同一個 N（500）。
3. **同 split**：同一個 caption-level 80/20。
4. **同 training budget**：同 epochs / batch / β；lr 各自用 sweep 揀（報 tokens seen）。
5. **同 eval**：同 prompts、同 seed 42、同 3 shards，paired。
6. **Controls**：π_SFT（同 prompts 重跑）+ **shuffled-label DPO-local**（一半 chosen/rejected 調轉）。

## 6. Eval：點樣先算「work」

| Eval | 內容 | 成本（每 model） |
|---|---|---|
| In-domain（主） | eval set 入面 131 個 table+chair prompts，RS on / **RB off** → **Stable@1** | ~1 h，~$1.2 |
| Rollback | 同 131 prompts，RB on → **rollbacks/build**（同 BrickDPO 可比，power 高） | ~1.3 h，~$1.6 |
| Shortcut（RQ4） | brick count、height、1×1 share、IoU to GT、CLIP（Elwin pipeline，CPU） | ~$0 |
| Transfer（optional） | 其餘 119 個其他 category prompts，RB off | ~1 h |

5 個 model（SFT、seq、prefix、local、control）× in-domain + rollback ≈ 11.5 h ≈ **$14**；加 transfer ≈ +$6。

**一個 variant 算「work」**（vs π_SFT）：
- rollbacks/build ↓ ≥ 25%（bootstrap CI 唔過 0），**或者** Stable@1 ↑ ≥ 10pp（paired McNemar p < 0.05；n=131 大約要 +10pp 先 significant）
- **同時** brick count 喺 SFT ±15%、IoU 跌 ≤ 0.05
- **同時** shuffled control 冇同樣改善
- Stable@1 報 strict 同 tol 1e-6 兩個版本（strict check 有 float noise，見 memory）。

**三個之間點排**：Stable@1 McNemar 兩兩比（local vs prefix、local vs seq）+ rollbacks/build 差嘅 CI。如果 rollbacks 跌但 Stable@1 唔升 → 同 BrickDPO 一樣，照寫，係 finding。

## 7. 時間線（ET）

| 幾時 | 做乜 | 答到咩問題 |
|---|---|---|
| Sat 11/28 ~1:25 AM | Pilot → build_pairs → G1 + G2 overfit | **Code 啱唔啱**（G2 過 = masking/tokenization 冇 bug）；m=5 pair 有冇 signal |
| Sat ~1:30 AM → ~9:30 PM | Harvest ~400 table+chair captions | — |
| Sat ~10 PM → Sun ~1 AM | build_pairs + 9-run lr sweep（Gate 3） | **Pairs 會唔會 generalize**（held-out acc ≥ 0.60） |
| Sun 11/29 | Final 3 variants + control（~1.5 h）→ eval 5 models（~11.5 h） | **有冇用**（Stable@1 / rollbacks） |
| Mon 11/30 朝 | 結果 + 圖 | Poster（Dec 2） |

任何 gate 唔過就停，返去改 pair 定義，唔好上 eval。

## 8. 成本總結

| 項目 | $ |
|---|---|
| Harvest 400 captions | ~24 |
| lr sweep + final training | ~5 |
| Eval（5 models，in-domain + rollback） | ~14 |
| Transfer eval（optional） | ~6 |
| Buffer（重跑、idle） | ~10 |
| **合計** | **~$50–60**（剩 $250） |

剩落嘅錢優先次序：(1) 第二個 training seed → (2) 1k pairs budget → (3) m ablation。
