# STATE（唯一現況檔，≤40 行；每個 thread 收之前更新）
更新：2026-12-01 12:08 ET。主導：[Fable 2] thread（03:42 ET 接手，所有 thread 向佢匯報）。時間全部 ET。Freeze Thu 12/3 23:59。

## 目標（Ivan 12/1 02:27，最新）
- **Work 行先，novelty 其次**：未見過嘅 caption 上，Stable@1 升 **兼** 似樣（DSG 兩個 judge / 盲標）升 **兼** 認得出類別特徵。做到 Thu 晏晝；做唔到先退返交現有 prefix-DPO。
- **Proposal 2（red team 同意，02:29 ET；全文 `notes/redteam_proposal2_20261201.md`；佢估過 gate 機會 15–25%）**：first-violation branching DPO（FVB）。
  Cut：V_phys = Gurobi 第一粒 unstable brick（同 upstream rollback index；connectivity 只做 pre-filter）；V_shape = 檯比例 prior（腳頂 + 腳中）。櫈只用 V_phys。N=4 sibling，ep2。
  主 arm FVB-main：chosen = stable + EOS + 冇撞頂 + 比例 + DeepSeek DSG ≥.8 兼 Q1；rejected = 物理或比例唔過。**Pair 兩邊 brick 數比要喺 0.8–1.25**。第二 arm 先加 DSG-only pair（≤1/3）。每對 tag phys / shape / DSG-only，held-out acc 分 type 報。
  Arm 失敗條件：dev n_ratio 比 ep2 跌 >10%；或 solid-box、fill>GT+.1、撞頂比率高過 ep2。DeepSeek 只揀 pair，Gemini 只 eval，唔可以對住 Gemini 調。
  Pilot 前 0-GPU check：joint chosen 每 sample 合格率，<12% 就放寬到 P10–P90。Poster 唔講「first」，cite Step-DPO / BrickDPO / Rollback-Free / PVPO。
- 成功 gate（dev 131，paired 對 ep2）：Stable@1 升（McNemar p<.05）；DSG 喺 Gemini 升（bootstrap 95% CI 唔包 0）、DeepSeek 同方向；Q1 pass rate 唔跌。之後 Thu fresh test 一次。

## 規則（Ivan 12/1 02:22）
- 今晚起由 Fable 揸主意；**每個決定要先同 Opus red team thread 達成共識先開波**。
- Box command 只經 Controller；每個實驗一個新 thread，做完即收，結果寫返呢度。
- Harvest once、全 log；fresh_test 只喺 Thu 用一次；Gemini $5 只用嚟驗證 + Thu eval。
- 新 pair 一律剔 `notes/speedup_review/pool_leak_drop_prefix_ids.txt`；rejected 只用 `stop_reason=eos`（撞頂另計）。

## 已知結果（dev 131，Stable@1 / DSG）
SFT .137/.849｜ep2 .443/.782｜ep4 .618/.754（唔再做 base）｜bonA .420/.837｜noE×2 .237/.778
- BoN = negative（held-out acc ~60%，學「細、矮」）。LLM repair、guard-SFT = negative。
- noE 新 caption paired check（partial 19 cap，Ivan 叫停）：Stable@1 +.026 n.s.，DSG −.09～−.12，brick −13%、矮咗 → dev +.013 係 noise。`noe_check/NOTES.md`。
- harvest2 batch 1（eos 109）：stable 檯 20/34 矮過 GT ≥3 層（n .41、foot .93 → 扁）；櫈 0/29。實心盒 3/63。
  Model 檯高度約 6–9 層，唔跟 GT。圖：`notes/h2_blob_check/`。

- DSG 第二 judge（Gemini，`dsg/results/gemini/SUMMARY.md`）：retest κ .87；對 DeepSeek per-q κ .65、arm 排名 ρ .92。兩個 judge 都話 ep4 / sftsup 跌 fidelity，ep2 對 SFT n.s.。
  → 規則：DeepSeek 揀 pair、Gemini eval；headline 只講兩個 judge 一致嘅結論。Gemini 剩 ~$4.2。bonA 喺 Gemini 下升唔升：未確認。

## 行緊（05:00 ET）
- Pilot 1 = fail（`notes/fvb_pilot/REPORT.md`）。規格 v2（03:41 ET 凍結）：d = (leg_frac, aspect) 到 P25–75 box 距離（櫈 0）；phys pair：chosen stable+eos+DSG≥.8+Q1，rejected unstable-eos 或撞頂，brick 比 0.8–1.25，chosen d ≤ rejected d + 0.02；只用 walk-back 後落地、Gurobi-stable 嘅 prefix。
- **Pilot 2 判咗（`notes/fvb_pilot2/REPORT.md`，0.902 box-h）：phys 26/49 cut = 53% PASS（櫈 20/32、檯 6/17）；43.2 對/box-h PASS；shape 1/6 caption FAIL（negative result，收）。** 39 對 = 櫈 30 + 檯 9，24 caption。檯 pair d .242/.242 = 純 stability。Probe .62/.62/.54。檯 chosen 偏高（median H 12 對 prior 9）。檯 prefix 15/41 walk-back 後仍 Gurobi-unstable。
- **進度 09:20 ET：cutoff 到（b05）。第一輪 train 喺 West 行緊（`it1_1418`）。** FVB-phys 240 對 / 168 caption（櫈 176、檯 64；scan 7.1%）。Train 190 對 / 135 caption（probe .54/.54/.53）；held-out 50 對 / 33 caption（probe .43/.43/.48 → 用全 held-out gate）。stab-h2 matched 190 對、held-out 55。6 epoch × 12 = 72 steps。檔：`notes/fvb_full/train_it1_1418/`（summary.json 有 sha）。Flagged yield 每批 50 / 62.5 / 69.4 / 53.6 / 57.1%。兩部機繼續 harvest（留畀可能嘅第二輪）。
- **第一輪結果（10:00 ET，`train_it1_1418/results/`）**：held-out acc 弱（FVB .61–.69、stab-h2 .61–.70，peak e3–e4），train loss 一路跌 = 背書跡象；chosen Δlogp/tok（held-out）e1 −.002，e2 起 −.014 至 −.034（原 bar −.0051 只有 e1 過）；stab-h2 ≈ FVB（held-out 睇唔到 floor 效果）。
- **事後量度修正（red team 10:00 ET，改嚴咗）**：M1' Δlogp 要兩個比較都過：(i) arm 喺自己 train chosen 對 ep4-vs-ep2 喺 ep4 train chosen（1.5×）；(ii) arm 喺 50 個 held-out chosen 對 ep4-vs-ep2 喺同一批 sequence（1.5×）；−.05 floor 照舊。M2' gate acc = min(trainer acc, pref_acc)，≥.65 兼 Wilson 下限 >.50。→ FVB 只有 e3（.68）、e4（.66）有機會，睇 M1'。
- **之後**：有 epoch 過 → 最後一個過嘅入 dev131（GPU 夠先兩個 arm，否則只 FVB）。冇 → 第二輪只改 dose：lr 5e-5、72 steps、大啲嘅 set（249 對，`train_it2_*`，準備緊）。第二輪都唔過 → FVB = negative，交返現有 prefix-DPO。
- **第一輪判咗 fail（10:11 ET）**：(i) 自己 train chosen：FVB e1 −.0009 過，e2–e6 −.009 至 −.019 唔過（bar −.0051）；(ii) ep4-vs-ep2 喺同 50 個 held-out chosen = −.0159 → bar −.0239：FVB e1、e2 過，e3–e6 唔過。兩樣都過只有 e1，但 e1 acc .61 唔過。
- **第二輪 I2（red team 10:12 ET，行緊）**：同一份 `it1_1418` 檔，只改 lr 2e-4 → 5e-5；seed、72 steps、sha、gate 全部一樣。
- **D-diag（red team 提、Fable 同意；it2 數字出之前寫低）**：ep4（真係升 Stable@1 嗰個）喺呢批 held-out pair 只得 29/50 = .58，即係 pair-acc gate 會否決 ep4 → held-out pair acc 係弱 proxy。所以 it2 之後**機械式揀一個** checkpoint 入 dev131（只 FVB arm，~40 min）：it2 最後一個過晒 pre-eval gate 嘅 epoch；冇就揀 it1 / it2 入面過到 (ii) 而 min-acc 最高嗰個（打和取早嗰個）；連 (ii) 都冇過 → 唔跑 dev131，FVB = negative。冇過 gate 嘅一律標「gate-failed diagnostic」；要過晒 dev131 成功 gate（兩個 tol McNemar、Gemini DSG CI > 0 兼 DeepSeek 同方向、Q1 唔跌、drift 同檯高度條件全清）先有資格入 fresh test。
- **第二輪結果（10:58 ET，`results_it2/`）**：lr 5e-5 下 chosen Δlogp 全部過（held-out 最差 −.0021，train −.0005），但 held-out acc 最高得 .60（FVB pref 26–31/50；stab-h2 28–35/55），train pref 172/190。冇 epoch 過晒 gate。
- **D-diag 機械式揀咗：FVB-phys it1 epoch 2**（24 steps、lr 2e-4；過 (ii)，min-acc .62 最高；(i) 唔過）→ 名 `fvb_it1_e2`，標「gate-failed diagnostic」。dev131 行緊（upstream sampler、兩部機、兩個 tol、drift、DeepSeek + Gemini DSG）。**Harvest 同 batch 取樣已停**（唔再開，除非 diagnostic 過晒成功 gate）。
- 事先寫低嘅預期（red team）：24 steps + held-out acc ~.62 → 兩個 tol 都顯著升 Stable@1 嘅機會低，null 係預期結果。
- **Poster 發現**：喺呢批 pair 上，preference 嘅 generalization（held-out acc）同保住 chosen likelihood 喺試過嘅每個 dose 都係 trade-off（lr 2e-4：acc .66–.69 但 chosen logp 崩；lr 5e-5：logp 穩但 acc ≤.60），同之前所有 arm 嘅 ~60% ceiling 一致。有冇 DSG floor 喺 held-out 睇唔出分別。
- **dev131 診斷結果（12:05 ET，`notes/fvb_full/dev131_fvb_it1_e2/`；DSG 未返）**：`fvb_it1_e2` 對 ep2：Stable@1 tol0 .443 → .603（+38/−17，p=.0065）；1e-6 .489 → .702（p=.0002）；櫈 .490 → .647 / .529 → .725，檯 .413 → .575 / .463 → .688。**但 fill .328 → .472（GT .320），fill>GT+.1 比率 24% → 58% → 觸發事先寫低嘅 densification arm-fail 條件。** n_ratio .91 → .96，細 brick 比例 .39 → .24，檯高度 median 11 → 9（GT 9.5；啱啱 2 層，過），檯出 P10–P90 .25 → .14（但 12 張檯 H=6，ep2 得 2）。
- **DSG（12:13 ET，`dsg/results/fvb_it1_e2_vs_ep2.md`）**：fidelity 跌。Gemini .688 → .609（diff −.079，CI [−.143, −.013]，顯著）；DeepSeek .763 → .706（−.058，CI 包 0，同方向）。櫈兩個 judge 都顯著跌。Q1 pass 跌（DS .863 → .809；Gem .824 → .771）。fill≥.8 實心 .015 → .061。→ 成功 gate 嘅 fidelity 部分明確 fail。
- **判定（red team 同意 12:06 ET）**：FVB =「dev 上兩個 tol 都升 Stable@1，但過唔到 densification guard」→ 預設**唔入 fresh test**，Thu 交現有 prefix-DPO。唔再做 FVB train / dev（D-diag 只准一個）。Red team 事先預期 null，估錯咗，照記。
- 補做（0 GPU，純描述）：ep2 / ep4 / fvb_it1_e2 三個 model 並排：fill>GT+.1 比率、扣除 densified build 後嘅 Stable@1（兩個 tol）。ep4 好可能一樣過唔到 guard（fill .361）。Poster 句子：「新 caption 上嘅 on-policy branching 24 steps 去到 ep4 水平嘅 Stable@1（.603 / .702 對 .618 / .626），但 densification 更重」。
- **留畀 Ivan 決定**：fresh test 預設唔包 FVB；如果佢想當一個「guard-failed」model 照報都得（所有送去 fresh test 嘅 model 都要報，就冇 selection bias）。
- 兩部機：推完 render / S3 之後 **stop**，等 Ivan（seed 2、fresh test）。
- （舊 fallback 句）it2 都唔得 → FVB = negative，交現有 prefix-DPO，停 harvest 慳 budget。
- Poster 老實話：held-out acc .61–.70，同之前所有 arm 嘅 ~60% 一樣；on-policy branching 加多 context 本身冇解決 preference 嘅 generalization。
- **全量 GO（red team 同意 04:55 ET）**：只做 phys cut（櫈 + 檯），設定同 pilot 2（N=4、檯冇 height stop、near-scratch ≤15%）。West 一直 harvest N=1；East 每批 `notes/shape_cut/fvb_full_bNN_{chairs,tables}.jsonl`（cut finder 約每 90 min 出）→ prefix check → 取樣 → DSG → gate thread 累積 `notes/fvb_full/fvb_phys_pairs.jsonl`、`stab_h2_pairs_all.jsonl`。Pilot 2 pair 入 train，pilot 1 唔入。
- **兩個 arm**（ep2 起、rpo 1.0、同 steps 同 seed）：FVB-phys（有 DSG floor）= 主；stab-h2（冇 floor，Ivan 嘅 stability-only）= ablation，**隨機抽到同 FVB-phys 一樣對數同櫈/檯比例**；全量冇 floor 版只喺有空位先 train，report-only。
- **新增 arm-fail 條件（dev131 檯，對 ep2）**：檯高度 median 郁 >2 層（任何方向），或落喺 prior P10–P90 外嘅比例升 >10pp。
- **G1 scan cut（red team 同意 04:58 ET）**：供應樽頸 = first_flagged=0（成個 build 全 flag，index 冇資訊；檯 25/35、櫈 11/39）同 walk-back 後 prefix 仍 unstable。呢兩類改用 CPU prefix scan：cut = 最長嘅落地兼 Gurobi-stable prefix，tag `cut_method=scan`。其他照舊（flagged）。防護：tol 1e-6 都 stable 嘅 idx-0 build 唔用；第一批 scan cut 自己過 phys ≥40% 先可以入 train；near-end（最後 10%）同 near-scratch 一樣 cap 15%；held-out / probe 分 cut_method 報。Scan 取樣要 Fable 另外 go。
  發現：idx-0 build 36 個入面 21 個喺 tol 1e-6 係 stable（tol artifact，檯 15/25、櫈 6/11）→ 剔走；scan 候選 b01 只得 15 個（檯 10、櫈 5），增幅有限。
- **Eval 規則加緊（red team 04:59 ET，Fable 同意）**：檯喺 tol0 嘅 Stable@1 唔可靠 → dev131 同 fresh test 每個 model 分類別報 tol0 同 1e-6 兩個 Stable@1；McNemar 成功 gate 要兩個 tol 都過；唔一致就 poster 以 1e-6 為主、tol0 照寫。
  **Scan mini-pilot PASS（05:48 ET）**：8/17 cut 有 pair = 47%（flagged 同批 50%），11 對 / 8 caption → scan pair 入累計（有 tag），scan batch 照常取樣。
  **Scan 收（D1，red team 06:56 ET）**：scan b02 只得 3/19 = 16%、15 對/box-h；合計 11/36 = 31%（flagged 50–63%、~68 對/box-h）。唔再取樣 scan cut；已砌嘅 17 對 scan pair 留喺 set（有 tag、分開報，poster 寫「flagged 加少量 scan，n=17」）。發現：全局 fail 嘅 build 同 walk-back 後仍 unstable 嘅 prefix 係差嘅 branch point。
- **Pair 規則加緊（同時）**：unstable 嘅 rejected 要 tol0 同 1e-6 都 unstable。
- **Train spec（red team 同意 05:42 ET；要 Fable 另外 go）**：
  - Cutoff（C1，red team 06:36 ET）：**第一個夠 ≥200 對兼 ≥150 caption（train ≥120）嘅 batch 邊界，可以早過 12:00 ET**；最遲 18:00。Train 喺 West（`harvest2/train_fvb.sh`，每 arm ~25 min，harvest 停 ~1 h），East 繼續取樣。
  - **第二輪（如有）只可以改 dose 或 data 量，唔可以改 pair 規則或 gate 門檻（睇第一輪 gate 之前寫低）；要另外同 red team 提。**Scan pair 要 mini-pilot 過先入。
  - Split：held-out = sha256(caption + "20261201") mod 100 < 20（固定，data 增加都唔會令 held-out caption 走入 train）。Train cap：near-scratch ≤15%、near-end ≤15%、每 caption ≤4 對。
  - Config：init = ref = ep2（`runs/final/models/prefix`），lr 2e-4 linear decay、β 0.1、bs 4×ga 4、max_length 6144、LoRA r32/α16 q,v、rpo_alpha 1.0、precompute ref logps；`train_dpo.py` sha d6776365。**6 epoch（約 60 steps；train set 大就減 epoch，總 steps ≤ ~72）**，每 epoch 一個 checkpoint。
  - 揀 checkpoint：每 epoch 記 held-out length-matched acc 同 Δlogp/token（`harvest2/ep4_dlogp.py`）同 drift 指標（solid-box、fill、重複層、n_ratio）；**最後一個過晒 pre-eval gate 嘅 epoch** 入 dev131，每 arm 一個，唔睇 dev 揀。Held-out acc 早 peak 後跌 = 背書，照寫。
  - **Held-out gate H1'（red team 同意 05:44 ET，取代舊 length-matched ≥.65）**：主 gate = 全部 held-out pair acc ≥ .65 兼 one-sided 90% Wilson 下限 > .50；前提係 held-out pair 自己嘅 shortcut probe 每個 Δ feature < .60。Probe ≥ .60 就退返 length-matched（≤10%）gate，嗰條路 n<15 當 uninformative（只靠 Δlogp gate + drift，poster 寫明）。Length-matched、分類別、分 cut_method 一律 report-only。near-end = cut 喺 source build 最後 10%。
  - dev131 eval（已 stage：`harvest2/dev131_eval.sh`、`dev131_drift.py`）：用 **upstream sampler**（同 ep2 存檔一樣：rs 500/0、seed 42、fp32），兩部機分 shard（先 5 caption 對數），post 喺 East；每 model ~45–70 min。Fast sampler acceptance test 未過（max Δ 1.7e-4 > 1e-4），eval 唔用。Solid-box 由 DSG thread 睇 render。
  - 背景事實：ep2 / ep4 唔係接力，係各自由 SFT 起嘅獨立 run（同一批 284 對；36 / 72 steps；rpo 關）。所以 FVB = ep2 再加 60 steps（累計 96 > ep4 嘅 72）→ 睇實 drift。Poster method box 要寫明 rpo 開咗（ep2 冇開）；dose curve 寫「within-run dose」。
- Poster 用字：「新 on-policy caption 上嘅 prefix-DPO + fidelity floor + proportion non-inferiority constraint」；唔 claim 比例改善；檯嘅 pair 比例（~23%）同檯 Stable@1 分開報。
- ep4-vs-ep2 校準：chosen Δlogp/token mean −0.0034 → **train 後 gate ≥ −0.0051**（`notes/fvb_pilot/ep4_dlogp_calibration.json`）。
- Harvest N=1（03:45 ET 起）；同 caption 內比較只可用之前 N=2 嗰批。h2ep2 rollback 關咗，冇 per-candidate Gurobi label，所以唔砌 local pair。

## 已收
- **A（刪 floating edit pair）= negative，red team 同意收（02:36 ET）**：held-out acc A .973 < A-ctrl 1.000；交叉測試 A 揀啱 .264（29/110）；chosen logp −99 nats。唔做 A-full / dev131 / A2。`edit_pairs/runs/`、design doc §10.2。

## FVB gate（全部預先講定，red team 同意）
- Pilot：phys ≥40% cut 有 chosen（near-scratch cut 即 prefix <5 粒或 <10% 另計，唔入數）；shape ≥3/10 caption 有 chosen；≥30 對/box-h；chosen 冇撞頂；pair brick 比 0.8–1.25。按 cut type 報撞頂比率。
- **檯 chosen band 已定：P25–P75（02:37 ET，Fable，未睇任何 pair）**。依據：joint 合格率（151 eos sample，含 DSG≥.8 + Q1）檯 17.9% ≥ 12% 門檻、櫈 49.3%、全體 31.8%（`notes/shape_cut/joint_pass_partial.json`）。「太高」嘅檯全量改喺 band 下限高度 cut。Near-scratch pair 全量 ≤15%。
- Prefix 乾淨度（02:47 ET，red team 同意）：pilot 50 個 prefix 有 25 個唔乾淨（19 有 floating brick、6 Gurobi unstable）。舊 pool（prefix-DPO / BoN）係 0/580 floating；但 58/63 個 stable build 中途都有暫時未落地嘅 brick，所以「放嗰刻未落地」**唔算**違反。
  Pilot gate 計全部 cut（除 near-scratch 同 5 個 first_flagged=0），乾淨 / floating / unstable prefix 分開報 yield。
  全量預設：phys cut **walk back 到最近一個全部落地嘅 prefix**（之後報 cut 位置中位數，再套 near-scratch 15% cap）；只有 floating-prefix yield ≥ 0.75× 乾淨嗰批、兼同長度子集 held-out acc 唔差，先保留原 cut。Gurobi-unstable prefix 全量剔走，除非 pilot 有 sibling 最後 stable。
- Train 前（0 GPU）shortcut probe：Δtokens / Δbricks / Δheight 各自做 1-feature logistic，CV acc ≥.75 就要先按長度 rebalance。
- Train 後、eval 前：(1) |Δtokens| ≤5% 子集嘅 held-out pair acc ≥.65（≥40 對）；(2) chosen Δlogp 每 token：唔差過 ep4-vs-ep2 喺自己 training pair 嘅 1.5 倍，兼唔低過 −0.05 nats/token。
- Arm 失敗條件同成功 gate：見上面「目標」。FVB train 要 Fable 第二個 go。全量 run 先用加速改動（`notes/speedup_review/FVB_SPEEDUP_20261201.md`）。

## 計劃
1. Seed 2：**Ivan 定：寫住 Thu 夜，到時佢自己決定。** 冇佢指示唔好排。（做嘅話：同原本 ep2→ep4 一樣 data / steps / config，只換 seed。）
2. Fast sampler 用落 eval 前要過 `notes/speedup_review/REVIEW_20261201.md` acceptance test；Wed 中午未過就全部用 upstream（200×5 ≈ 5 box-h）。最終 model 唔可以混 sampler。dev131 可以兩部機分擔（先對 5 條 caption 兩邊一致）。
3. Train 用 East 嗰份 `train_dpo.py`（有 `--precompute_ref_log_probs`），抄返 shared folder + S3，每個 arm 記 sha。
4. Wed 朝開 poster thread。Wed 23:00 同 red team 揀 fresh test model：SFT、ep2、ep4、（seed 2 如有）、最好嘅新 arm；bonA 要兩個 judge 都撐。之後唔再揀。
5. Thu：12:00 停 train；下晝 fresh test 一次；18:00 最後 GPU job。
6. 換手：FVB pilot gate 有結果時，Fable thread 更新呢個檔再換新 thread。新 thread 必讀：本檔 + `notes/redteam_*_20261201.md`（三份）。Coordinator 每個鐘叫 Fable review 一次。

## 等 Ivan
- 盲標 60 對（DSG 驗證）。

## Budget
估算已用 ~$120 / $270（未對 billing）。兩部機開到 Thu ≈ 再 $170 → 要停機慳。第二 account 未經 Ivan 唔用。
