# STATE（唯一現況檔，≤40 行；每個 thread 收之前更新）
更新：2026-12-01 13:15 ET，[Fable 2] thread。時間全部 ET。Freeze Thu 12/3 23:59。舊版全文：`notes/archive/STATE_archive_20261201_1215ET.md`。

## 目標同規則（Ivan 12/1）
- Work 行先：未見過嘅 caption 上 Stable@1 升 兼 fidelity（DSG 兩個 judge）升 兼 認得出類別。做到 Thu 晏晝；做唔到就交現有 prefix-DPO。
- Fable 揸主意，每個決定先同 Opus red team 達成共識；box command 只經 Controller；每個實驗一個新 thread。
- Harvest once、全 log；fresh_test 只喺 Thu 用一次；DeepSeek 揀 pair、Gemini 只 eval（剩 ~$2.2 / cap $3）。
- Seed 2：寫住 Thu 夜，**Ivan 自己決定**，冇佢指示唔排。

## 而家局面：FVB 做完，判定 = 唔達標（red team 同意）
- FVB（first-violation branching DPO，phys only）：pilot 2 phys 53% / 43 對每 box-h 過；shape cut 同 scan cut = negative（1/6 caption；31% yield）。全量 6 批 314 cut / 310 caption → 240 對 / 168 caption（櫈 176、檯 64）。
- Train（ep2 起，190 對 train / 50 held-out，`notes/fvb_full/train_it1_1418/`）：it1 lr 2e-4：held-out acc .61–.69 但 chosen logp 崩；it2 lr 5e-5：logp 穩但 acc ≤.60。兩輪都過唔到 pre-eval gate。有冇 DSG floor（stab-h2 arm，Ivan 嘅 stability-only）睇唔出分別。
- dev131 診斷（機械式揀 it1 epoch 2 = `fvb_it1_e2`，24 steps；`notes/fvb_full/dev131_fvb_it1_e2/`）：

| dev131 | ep2 | ep4 | fvb_it1_e2 |
|---|---|---|---|
| Stable@1 tol0 / 1e-6 | .443 / .489 | .618 / .626 | .603 / .702（對 ep2 p=.0065 / .0002）|
| fill（GT .320）/ dense 比率（fill>GT+.1）| .328 / .24 | .361 / .31 | .472 / .58 |
| stable 兼唔 dense（131 做分母）| .359 / .374 | .420 / .420（n.s.）| .267 / .282（差過 ep2，櫈 p≈.03）|
| DSG DeepSeek / Gemini | .763 / .688 | (.754 DS) | .706 / .609（Gemini 顯著跌）|

- 結論：FVB 用 24 steps 去到 ep4 水平嘅 Stable@1，但靠 densify（實心化），fidelity 跌、Q1 跌 → 過唔到事先寫低嘅 densification guard，**預設唔入 fresh test**。ep4 扣除 dense build 後對 ep2 都唔顯著（+24/−16，p=.27）→ ep4 嘅升幅有一部分都係 densification，poster 要老實寫。
- Poster 可用嘅發現：(1) 喺呢批 pair 上，preference generalization 同保住 chosen likelihood 係 trade-off（~60% held-out ceiling，同之前所有 arm 一致）；(2) held-out pair acc 係弱 proxy（ep4 喺呢批 pair 得 .58）；(3) tol artifact：idx-0「unstable」build 有 21/36 喺 1e-6 係 stable → Stable@1 一律報兩個 tol；(4) 全局 fail 嘅 build 同 unstable prefix 係差嘅 branch point；(5) shape / 比例 cut 冇產量。
- 已知結果（dev131，Stable@1 tol0 / DSG DS）：SFT .137/.849｜ep2 .443/.782｜ep4 .618/.754｜bonA .420/.837｜noE×2 .237/.778。BoN、LLM repair、guard-SFT、A（刪 floating）、noE、FVB = negative。

## 行緊（13:15 ET）
- **stab-h2 dev131（Ivan 要求）**：`stab_h2_it1_e2`（同 FVB 同 dose；係 matched 190 對，唔係全量 no-floor set），兩部機已重開，表約 14:15 ET。機開住唔停（West 有舊 auto_shutdown cron，用 ~/KEEP_ALIVE 頂住）。
- **診斷**：train pair 入面 chosen 比 rejected 實（116 對 52），probe 之前冇睇 fill → densification 係 label 帶嚟（stable ⇔ 實心）。
- **P3 FVB-fill（red team 同意，post-hoc arm）**：pair 加 fill non-inferiority filter（F-a Δfill≤+.02 / F-b |Δfill|≤.05 / F-c sign-balanced，機械式揀：所有 probe（加咗 Δfill、Δsmall-brick、Δrep_layers、Δsolid-box）<.60 兼 ≥120 對 / ≥90 caption，留最多對嗰個）。Pool = no-floor phys pair。ep2 起、lr 2e-4、**step 24 嘅 checkpoint（事先定）**。用 dev131 全套成功 gate（連 densification guard、stable-and-not-dense McNemar）判。冇 filter 合格就唔 train，結論 =「呢批 pair 入面 stability 同 density 分唔開」。預期：攞走 density 可能連 stability 升幅都冇埋。

## 等 Ivan 決定
1. Thu 交咩：預設 = 現有 prefix-DPO（ep2 做主、ep4 做 dose curve，連 dense 修正數字）。
2. Fresh test（Thu 一次）包唔包 `fvb_it1_e2` 做「guard-failed」model 照報（所有送去嘅 model 都要報）。
3. Seed 2 做唔做（Thu 夜）。
4. 盲標 60 對（DSG 驗證）仲未做。

## 計劃（未變）
- Wed 朝開 poster thread；Wed 23:00 同 red team 定 fresh test model：SFT、ep2、ep4、（seed 2）、（FVB 如 Ivan 要）。之後唔再揀。
- Thu：下晝 fresh test 一次（upstream sampler；fast sampler acceptance 未過，唔用）；18:00 最後 GPU job。eval script：`harvest2/dev131_eval.sh`、`dev131_drift.py`（兩個 tol、分類別、drift）。
- 檔案位：pair `notes/fvb_full/`；cut `notes/shape_cut/`；pilot 報告 `notes/fvb_pilot*/REPORT.md`；DSG `dsg/results/`；red team `notes/redteam_*_20261201.md`。

## Budget
估算已用 ~$150 / $270（未對 billing）。兩部機已停。第二 account 未經 Ivan 唔用。
