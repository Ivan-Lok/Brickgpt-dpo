# 細 build 先 DPO（curriculum / iterative）方案比較（2026-11-28）

> 由 3 個 reviewer（DPO algorithm / experiment design / compute & schedule）分開諗，再由我綜合。未執行任何嘢。
> 時間用 ET，由 Sat 11/28 ~6 AM 開始計。g5.2xlarge $1.21/h，budget 剩 ~$220。

## TL;DR
- **你個 idea 本身 sound**：Round 2 用 Round-1 model 再 harvest = 標準 **iterative / on-policy DPO**（Xiong et al. 2024、Pang et al. 2024 iterative RPO）。
- **但「細先」帶嚟嘅好處主要係 pair 數多咗，唔係 curriculum 本身。** 得幾百對 pair、train 1–2 個 epoch，次序影響好細。
- **shortest_first 已經免費做咗細先**：細 build 嘅 pair 會最先出。
- **建議 Plan C（hybrid）**：
  - Poster 用 Round 1（細 build pairs，三個 format）。
  - Sun 1 AM 睇 Round 1 結果先決定做唔做 Round 2，Round 2 留畀 final report。
  - 加做 **salvage local pairs**（0 GPU）。

---

## 1. 三個 reviewer 嘅重點

| 角度 | 重點 |
|---|---|
| Algorithm | ① 細 build 學到嘅 signal（33/34 pair 係「唔好放浮空 brick」）同 build 大細無關，應該 transfer 到大 build。② 真正嘅 shift 係 **context**：大 build 嘅 rollback 點喺好長嘅 P 後面，Round 1 未見過 → 按 \|P\| 平衡。③ ref model：Round 2 用 **merged R1 + fresh LoRA，ref = R1**。④ 加 NLL term on y_w（RPO，weight 0.2–1）防 chosen logp 跌。 |
| Experiment design | ① 如果 Round 2 有用，可能係因為 (a) pair 多咗 / step 多咗，(b) 細先嘅次序，(c) on-policy。要同 pair 數嘅 control 先拆得開。② **「細」要用 GT brick count 定，喺 generate 之前定**。唔可以用「harvest 出到 stable final」嚟定，否則係 select on outcome。③ n=131 paired McNemar 大約要 +10–12pp；**rollbacks/build 做 co-primary**（Wilcoxon + bootstrap）。 |
| Compute | ① 錢唔係限制，**一部 GPU 一次只做到一樣嘢**先係。② 大 caption 喺 SFT 下 yield 好低（10/31），慢慢 harvest 嘅 ~6–8 h 唔抵，省落嚟嘅時間啱啱夠 Round 2 re-harvest。③ 頭 31 條 longest_first 已經係大 build 嘅 SFT baseline（10/31 stable），Round 2 用同一批 caption 就可以直接比 yield。 |

**我修正一點**：algorithm reviewer 話 prefix format「y_w 有 EOS、y_l 冇」，但 `build_pairs.py` 嘅 prefix format 其實**兩邊都有 EOS**。不過 prefix 同 seq 嘅 length shortcut risk 仍然存在：y_w 短，DPO 就會學「早啲停」。所以三個 format 都要報 \|y_w\| − \|y_l\| 同 brick count。

---

## 2. 方案

| | A：一輪，harvest 做晒 | B：兩輪，poster 等 Round 2 | **C：Hybrid（建議）** | D：Salvage（加喺 A/C 上面） |
|---|---|---|---|---|
| 做法 | shortest_first 做晒 397 條（~Sun 3 AM），train 3 format + control，eval | Sat 4 PM 停 harvest → R1 → 用 R1 re-harvest ~130 條大 caption → R2 → eval | Sat 4 PM（或 ≥500 pairs）停 harvest → R1 三個 format + control → eval → **Sun 1 AM gate** → 過咗就 overnight 用 R1 re-harvest 大 caption | 每次 regeneration 由 P_k 開始、直到下一粒 unstable brick 之前嗰段當 y_w，就算 final unstable 都用到。再用 Gurobi check P_k⊕y_w[:5] |
| Poster 結果 | 一輪 3 format | R1 + R2 | R1 三個 format（R2 寫 preliminary） | 大 build 嘅 local pairs 多咗 |
| 去到 poster 嘅成本 | ~$35–40 | ~$45–50 | ~$30 | ~$0 GPU（CPU + Gurobi） |
| 總成本 | ~$40 | ~$50 | ~$70–90（包 final report） | — |
| Claim | 「DPO distill rollback 有冇用」 | + iterative，但冇 control 就拆唔開原因 | 同 A，再加 R2 做 final report | — |
| Risk | ~7 h GPU 用喺低 yield 嘅大 caption | 一 slip（adapter load bug、R1 差）poster 就冇主結果 | 低：Sun 1 AM gate 唔過就變返 A | 只適用 **local**（seq/prefix 要完整 y_w + EOS）；要改 code |

### 三個 format 點放
- **Round 1**：seq / prefix / local m=5 + shuffled control，全部同一批 triples、同 N、同 lr、同 NLL term。
- **Round 2**：**只做 local m=5**（main method），唔係 budget 會爆。
- Salvage pairs 只入 local，所以要另外報「local（同 triples）」同「local + salvage」兩個數，唔係對 seq/prefix 唔公平。

### 「細」點定
- **用 GT brick count（dataset 本身），喺 generate 之前定**，寫入 EXPERIMENT_LOG 先開始 train。
- 建議用 397 條 train caption GT count 嘅 **median**（或者 tertiles）做 cutoff。用 shortest_first 喺 4 PM 停嘅話，cutoff 就係停嗰陣去到嘅 GT count，照樣記低。
- 用同一個 cutoff 將 131 個 eval prompt 分做 small / big 兩層：
  - 主 metric = 全部 131 個 prompt。
  - 分層只係 descriptive，每層得 ~65 個 prompt，要差 ~+20pp 先 significant。
- 參考：algorithm reviewer 估「細 ≤ ~150 bricks、大 ≥ ~250 bricks」。可以用現有 log 畫 final-stable rate vs brick count 對一對。

### Final report 要補嘅 control（Round 2 先需要）
- **C1**：同 N、mixed-size、全部 SFT harvest 嘅 pairs，train 一輪 → 拆開 (a) pair 多咗
- **C3**：R1 用返 R1 data train 長啲 → 拆開 (a) step 多咗
- 有第二部機先做 C2：offline 細先再大，全部用 SFT data → 拆開 (b) 次序 vs (c) on-policy
- Claim 只寫有 control 撐住嗰層。

---

## 3. Plan C 時間線（ET）

| 時間 | 做乜 |
|---|---|
| Sat 6 AM – 4 PM | shortest_first harvest，每 2 h 睇 pair 數；≥500 pairs 或 4 PM 停 |
| 同時（CPU） | 寫 + 測 salvage（D）；用 2 條 caption 測 harvest 可唔可以 load LoRA / merged model |
| Sat 4 – 5 PM | build_pairs → train R1 local / prefix / seq / shuffled（lr 1e-4 + NLL term） |
| Sat 5 PM – Sun 1 AM | Eval：R1-local RB off + RB on；其他 RB off（~6.5 h） |
| **Sun ~1 AM gate** | R1 Stable@1 > 22%（或 rollbacks ↓）**而且** brick count / IoU 正常 → 用 R1 re-harvest 大 caption（~10 h，~$12）；唔過 → 繼續 SFT harvest 中型 caption（= Plan A） |
| Sun – Mon | Poster 用 R1 結果 |
| Tue 之後（有第二部機更好） | R2 train + eval、C1/C3、第二個 seed → final report Dec 10 |

**唔夠時間嘅話，砍嘅次序**：
1. 除 main model 外嘅 RB-on eval
2. DPO-seq
3. Poster 前嘅 R2
4. Shuffled control 只跑 RB off

**唔可以砍**：baseline、R1-local、brick count / IoU check。

## 4. 要你決定 / OK 嘅嘢
1. 揀方案（建議 C）。
2. 要唔要加 salvage（D）：要改 `build_pairs.py`，加一個 local-only 嘅 pair source。
3. NLL term（RPO）：`train_dpo.py` 要加一個 flag。三個 format 會一齊開。
4. Harvest 停喺邊：Sat 4 PM，定 ≥500 pairs（邊個先到就停）。呢個要經 EC2 thread 執行。
