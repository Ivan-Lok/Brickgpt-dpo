# Iterative DPO plan v2：R1 細 build → R2 大 build（2026-11-28）

> 3 個 reviewer（algorithm / experiment design / compute）按新 timeline 再討論，以下係綜合結果。未執行任何嘢。時間全部係 ET。
> 取代 `curriculum_dpo_options.md` 嘅 Plan C。方向用 Ivan 揀嗰個：R1 先 train 細 build，R2 再用 R1 model re-harvest 大 build。
> **2026-11-28 更新：Ivan 確認 poster 係 Wed 12/2 交**，final report Thu 12/10。主 schedule 用 §5B，§5A 留返做 Dec 3–10 final report 參考。

## TL;DR
- **SFT harvest 唔好提早停**，397 條做晒（ETA Sun 11/29 ~1–6 AM）。C1 / C2 control 要用大 caption 嘅 SFT pairs，而且呢批 pairs 亦係 R2 yield 嘅 baseline。
- **「細」用 GT brick count 定，今日寫低先開始 train**：397 條 caption GT count 嘅 median（估計 ~130–150 bricks），同一個 cutoff 用嚟分 131 個 eval prompt。
- **想早啲見到 R1 有冇學識「唔好咁傻」**：細 caption harvest 完（估 Sat 下晝）可以停 harvest ~1.5 h，train 一個 R1-peek 再做 RB-off eval，Sat 夜就有第一個 signal。呢個只係 peek，正式 R1 用 freeze 咗嘅設定再 train。
- **R2**：merge R1 → fresh LoRA，ref = merged R1；用同一批大 caption 再 harvest；train 嘅時候加 ~20% R1 pairs replay。
- **Controls**：C0 shuffled、C1 同 N mixed-size SFT pairs、C2 offline curriculum、C3 R1 train 長啲。冇 C1 就唔可以 claim iterative。
- **成本**：~$90–100，剩 ~$120。限制係 GPU-hours，唔係錢。

---

## 1. R1（細 build）

| 項目 | 設定 |
|---|---|
| Data | GT ≤ cutoff（median）嘅 caption 出嘅 pairs。目標 400–600 local pairs（包 salvage） |
| Fallback（今日寫低） | 少過 ~300 pairs 就將 cutoff 擴到 2/3 tertile。睇完 pair 數先改 = select on outcome，唔得 |
| Format | **local m=5（main）**；seq / prefix 用同一批 R1 pairs 做一輪 baseline，放最後做 |
| Hyperparams | β 0.1、lr 1e-4、LoRA r32 q/v、2 epochs、batch 16、max_length 6144 |
| 監察 | `logps/chosen`（R2 displacement）、brick count、IoU、\|y_w\| − \|y_l\| |

## 2. R2（大 build，on-policy）

| 項目 | 設定 |
|---|---|
| Captions | GT > cutoff 嘅同一批 caption（~200 條），用 R1 model harvest，RS on、max_regen 5、同 sampling seed |
| Init / ref | merge R1 LoRA → fresh LoRA；**ref = merged R1**（標準 iterative DPO） |
| Data | R2 pairs + ~20% R1 pairs replay（防 forgetting）；pair 數 cap 喺 N2 |
| 本身就係一個 result | 同一批大 caption：final-stable rate、y_w rate、pairs/caption，SFT vs R1（paired） |
| Risk | R1 rollback 少咗，y_l 都會少，所以 pair 總數可能反而跌。y_w rate 同 pair 數要分開報 |
| 前置 | Harvest script 要識 load LoRA / merged model。正式跑之前用 3 條 caption 做 smoke test |

## 3. Controls（全部 local m=5，同總 N、同 steps）

| | 做法 | 拆開咩 |
|---|---|---|
| C0 | Shuffled labels（R1 同 R2 各一個） | 效果係咪真係嚟自 preference |
| **C1（必要）** | 一輪 DPO from SFT，用同 N1+N2 嘅 mixed-size SFT pairs | R2 嘅改善係咪只係 data / step 多咗 |
| C2 | R1 → 再用大 build 嘅 **SFT** pairs train（冇 re-harvest） | on-policy vs 只係「細先大後」 |
| C3 | R1 用 R1 data train 到同 R1+R2 一樣多 step | 只係 train 長咗 |

- **Seeds**：R1、R2、C1 各 2 個（有第二部機就 3 個）；C2、C3、C0 各 1 個。Eval 用同 sampling seed，paired。
- **Stats**：Stable@1 用 McNemar（overall + small/big 分層），rollbacks/build 用 Wilcoxon + bootstrap CI。Primary 係 overall 131 個 prompt；分層只係 descriptive，每層 ~65 個，要差 ~+20pp 先 significant。
- **Claim ladder**：
  - DPO > SFT（要 C0）
  - 唔係只係 data 多（要 C1 / C3）
  - on-policy 有用（要 C2）
  - 只寫有 control 撐住嗰層。

## 4. 未決定（R1 正式 train 之前要 freeze，所有 run 一致）
1. **Salvage local pairs**（改 `build_pairs.py`）：final unstable 都可以由 regeneration attempt 抽 y_w[:5]，再用 Gurobi check P⊕y_w[:5]。只適用 local。3 個 reviewer 都建議加。
2. **NLL / RPO term on y_w**（`train_dpo.py` 加 flag，weight ~0.5）：防 chosen logp 跌（G2 已經見到）。3 個 reviewer 都建議加。
3. **R1-peek**：Sat 下晝停 harvest ~1.5 h，早啲睇 R1 有冇效。

---

## 5A.（已唔用）原本 poster ~Dec 8–10 嘅 schedule：只係留做 Dec 3–10 final report 嘅參考

| 日期 | GPU | Off-GPU | $ |
|---|---|---|---|
| **Sat 11/28** | SFT harvest（shortest_first）。（Optional）下晝做 R1-peek：train + RB-off eval ~1.5 h | 寫低 cutoff + fallback；寫 salvage、NLL flag、harvest load LoRA；用 pilot pairs dry-run | ~$20 |
| **Sun 11/29** | ~1–6 AM harvest 完 → build pairs → train R1 ×2 seeds + C0 → RB-off eval → 3 條 caption R1-harvest smoke test → **overnight R2 harvest（~10 h）** | — | ~$25 |
| **Mon 11/30** | R2 harvest 完 → train R2 ×2、C1 ×2、C2、C3 → RB-off evals | 睇 yield：SFT vs R1 | ~$12 |
| **Tue 12/1** | 繼續 evals；RB-on 跑 SFT / R1 / R2 / C1（有第二部機就並行） | — | ~$15 |
| **Wed 12/2 – Thu 12/3** | seq / prefix 一輪 baseline（R1 data）+ 補做 evals + buffer。**Thu 夜 freeze 結果表** | — | ~$10 |
| **Fri 12/4 – Sun 12/6** | 停（留 ~$10 做 rerun） | Stats、圖、brick count / IoU 分析 | — |
| **Mon 12/7 – Wed 12/9** | — | Poster + report | — |
| **Thu 12/10** | — | Submit | — |
| **合計** | | | **~$90–100** |

## 5B. ★ 主 schedule：poster Wed 12/2

- **Sat – Sun 11/29**：同 5A 一樣（R1 ×1 seed、C0、**C1 用同 N1 嘅 mixed-size SFT pairs**，即係「細先 vs mixed」）。
- **Sun 夜**：照樣跑 R2 harvest。
- **Mon 11/30 夜 freeze poster 結果**：SFT vs R1 vs C1 vs C0，RB-off Stable@1（overall + 分層）、R1 嘅 rollbacks/build、brick count / IoU。
  - R2 部分只放 **R2 harvest yield（SFT vs R1）**，寫做 preliminary iterative evidence。
- **Tue 12/1**：做 poster，GPU 只跑 R1 嘅 RB-on。
- **Dec 3–10**：R2 train + eval、C2 / C3、seeds、seq / prefix → final report。
- Poster 唔放 seq / prefix。

## 6. 唔夠時間砍嘅次序
1. Controls 嘅 RB-on eval
2. C2 / C3 嘅額外 seeds
3. seq / prefix baseline
4. R2 嘅 ref = SFT ablation（本身就係 optional）

**唔可以砍**：baseline、R1、R2、C1、brick count / IoU check。
