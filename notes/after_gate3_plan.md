# Gate 3 之後嘅計劃（2026-11-28 6 PM ET）

> 3 個 reviewer（algorithm / experiment design / compute）睇完 Gate 1–3 結果之後討論，以下係綜合。未執行任何嘢。時間全部係 ET。Poster freeze 喺 Mon 11/30 夜，Wed 12/2 交。

## TL;DR
- **最大 finding**：98% pairs 教嘅係 **connectivity**（唔好放浮空 brick），**唔係 load-bearing physics**（得 2%）。唔使收埋，反而係 poster 嘅主軸：「DPO distill 到 rollback 入面 connectivity 嗰部分」。
- **新 primary metric：failure decomposition**。每個 RB-off eval build 分成三類：stable / floating（有 brick 冇路接返地面）/ physics（全部連住但 Gurobi 唔過）。
  - 呢個 metric 同 pairs 教嘅嘢完全對應，所以 power 比 Stable@1 高。
  - 只係 CPU post-processing，唔使 GPU。
  - 如果 Stable@1 唔郁但 floating 跌，就變成一個 finding，唔係 null result。
- **Full run**：5 個 model（SFT、local、shuffled、prefix、seq），全部 train 喺 284 pairs，eval 131 個 prompt。
- **NLL 唔加**、**salvage 留返 R2**：3 個 reviewer 都同意。
- **R2 = 用 R1 re-harvest 大 build**：R1 搞掂浮空 brick 之後，剩低嘅 rollback 應該偏向 physics。即係 on-policy 會自動搵出更難嘅 failure。
- 去到 poster GPU 大約 15–30 h，**~$20–36**，剩 ~$165。

---

## (a) Full run 設計

| 項目 | 決定 |
|---|---|
| Local lr | 揀 held-out acc 最高、而且 chosen logp 冇跌嘅 lr。n=57，相差 <0.1 當打和，揀細啲嗰個 → **2e-4**，除非 3e-4 / 5e-4 跑完明顯好啲 |
| seq / prefix lr | 用同一個 split，sweep {1e-4, 2e-4}（加 3e-4 都得），~1 h。冇時間就用 local 嘅 lr，poster 寫明「not tuned」 |
| Final train | 用晒 **284 pairs** 再 train。Held-out acc 用 Gate 3 嘅數報。131 個 eval prompt 係另一批，所以冇 leak |
| Shuffled control | 同 local 一樣 lr、一樣 steps、一樣 284 pairs |
| Eval | RB off：5 個 model 全部做（Stable@1 + decomposition + brick count + IoU）。RB on：SFT + local（rollbacks/build）。全部用同 sampling seed |
| Seeds | Local 加多 1–2 個 seed（只做 RB off）。其他 model 1 個 seed |
| Stats | Stable@1 同 floating rate 用 McNemar；floating bricks/build 同 rollbacks/build 用 Wilcoxon + bootstrap CI |

## (b) NLL / RPO term：唔加
- Local 喺揀嘅 lr chosen logp 冇跌。而家加會多一個 variable。
- 例外：seq / prefix sweep 時見到 chosen logp 跌，或者最後揀咗 ≥3e-4，就喺 report 加一個 RPO run。
- ⚠ Reward margin 好細（0.038），behavior 改變可能都細，唔好 overclaim。

## (c) Salvage pairs：留返 R2 / report
- Salvage 只會加多啲同類嘅 connectivity signal，poster 唔需要。加咗仲會改變 pair mix，搞亂 R1 嘅結論。

## (d) R2 方向

| 方案 | 評價 |
|---|---|
| **① 用 R1 re-harvest 大 build（建議）** | Caption 同 domain 唔變。可以測一個量得到嘅 claim：R1 搞掂 floating 之後，rollback 種類會 shift 去 physics。兩次 harvest 都記低 failure type，計呢個 share 係免費 |
| ② 新 category（cantilever / overhang） | Domain 同難度一齊變，又要新 eval set → future work |
| ③ Physics-only filter | 得 7 對 pair，train 唔到 → 唔做 |

- **Poster 前**：用 R1-local harvest ~60–100 條最大、之前冇出到 pair 嘅 caption（~4–5 h）。Poster 放「floating vs physics share：SFT harvest vs R1 harvest」，寫做 preliminary。
- **條件**：R1-local 嘅 RB-off eval 要見到 floating rate 有跌，先做 R2 harvest。唔跌嘅話，R2 harvest 冇意思。
- **R2 training**：有時間就 Sun 下晝做（ref = merged R1，1 個 seed，標 preliminary）；冇時間就留畀 report。C1 / C2 / C3 controls 都係 Dec 3–10 先做。

## (e) 點樣誠實咁 frame

**標題級 claim**：「Rollback-distilled DPO mainly teaches connectivity (no floating bricks); load-bearing failures remain the job of test-time rollback.」

Poster 主圖：SFT vs 各 DPO model 嘅 stable / floating / physics 三段 stacked bar。

**Expected pattern**：
- Floating ↓，physics 唔變 → 支持呢個 framing。
- 如果 Stable@1 都升 → bonus。
- 如果 floating 都唔跌 → pair acc 嘅 gain 冇 transfer 到 generation，要照寫。

其他要寫嘅：
- Pair 組成：98% connectivity / 2% physics（7 個 case：5 個 stud overload、2 個 large residual）。
- Strict stability check 嘅 float noise，同 tol 1e-6 嘅修正。

## Ivan 問：local m=5 真係教到「唔好放浮空 brick」？
- **原理上係**：y_w 同 y_l 共用同一個 prefix P，y_l[0] 就係嗰粒浮空 brick，y_w[0] 係接得到嘅 brick。DPO 主要推低嗰粒 brick 嘅座標 token。
- **證據**：held-out acc 0.75 vs shuffled 0.42 → 識得跨 caption generalize。
- **Caveats**：
  - y_l[1:5] 多數係普通 brick，等於 noise，會沖淡 signal。
  - 可能學到 shortcut（例如鍾意 z 細啲嘅位）。
  - 要靠 floating-rate metric 先證明到 generation 有冇改變。
- **Report ablation**：m=1（只比 y_l[0] vs y_w[0]），係最乾淨嘅 test。

---

## Schedule（ET）

| 時間 | GPU | CPU / 其他 |
|---|---|---|
| **Sat 6–9 PM** | lr 3e-4 / 5e-4 跑完；seq / prefix lr sweep → 揀 lr | 寫 failure decomposition script（可以用 `pair_quality.py` 個 floating check） |
| **Sat 9–10:30 PM** | Train final local / shuffled / prefix / seq（284 pairs） | — |
| **Sat 10:30 PM – Sun 7 AM** | Overnight eval queue：RB off ×5（SFT、local、shuffled 排先），再 RB on（SFT、local） | ~2 AM check queue 有冇斷 |
| **Sun 7–10 AM** | Local seed 2（train + RB off） | Decomposition + stats |
| **Sun 10 AM – 3 PM** | **Gate**：local floating rate 有跌 → R2 harvest，用 R1 做 ~60–100 條大 caption | 計 failure-type shift |
| **Sun 3 PM – Mon AM** | （Optional）train R2 + RB-off eval（preliminary）；剩低時間做 buffer / rerun | 出圖 |
| **Mon 11/30** | 冇新 compute（除非要 rerun） | Poster；**11 PM freeze** |
| **Dec 3–10** | R2 seeds、salvage、C1 / C2 / C3、m=1 ablation | Final report |

**唔夠時間砍嘅次序**：
1. R2 RB-on
2. R2 training
3. Local 額外 seeds
4. 成個 R2 harvest（搬去 report）

**唔可以砍**：SFT / local / shuffled 嘅 RB-off eval，同 failure decomposition。

## 要你拍板
1. Primary metric 加 **failure decomposition（floating rate）**，同 Stable@1 並列。
2. NLL 唔加、salvage 留返 R2。
3. R2 harvest 喺 Sun 做，條件係 local floating rate 有跌；R2 training 有時間先做。
4. seq / prefix 做唔做短 lr sweep（~1 h）。唔做就用 local 嘅 lr，poster 寫明 not tuned。
