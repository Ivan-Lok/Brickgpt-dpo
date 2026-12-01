# [Opus] FVB pipeline 加速審查（2026-12-01 02:45 ET，只讀，冇郁 box）

數據：S3 `xfer/{east,west}/ep2s_*_0722.tgz`（harvest2 samples，East 3 worker、West 6 worker）+ 現有 code。
限制照跟：sampling 分佈不變、fp32、harvest-once log 全開、pilot 同 full 要同一設定（所以要改就喺 pilot 開波前改）。

## 實測（per worker）
- 生成：~0.2–0.6 s/brick（West 07:00 後跌到 0.2–0.37，似係轉咗 fast sampler；East 有 DPO train 爭 GPU ~0.5）。一個 sample 中位 ~40 s、~80 粒。
- **每個 sample 生成完之後嘅 CPU labeling gap**（`_attempt_record`：Gurobi tol + strict + raw 3 次 solve + floating 檢查）：中位 2–11 s，200+ 粒嘅 build 去到 20–36 s → 佔 worker 時間 5–25%，期間嗰個 worker 唔用 GPU。
- 未知：GPU util / VRAM / vCPU 數 → 見 #0。

## 排名（speedup × ease）

| # | 項目 | 預計加速 | 工夫 | 改唔改 output |
|---|---|---|---|---|
| 0 | **先量**：兩部機各跑 60 s `nvidia-smi dmon -s um`、`nproc`、`uptime`、`free -g` | 決定 #4/#5 | 2 min | 唔改 |
| 1 | **Stage 1 唔使跑**：V_phys cut = harvest row 已有 `first_flagged_idx_strict`（tol0 per-brick stress ≥1 第一粒 = upstream rollback index）；V_shape = `shape_cut.py` 純 Python | 成個 stage → 秒級 | 0 | 唔改（抽 20 行重算一次對數） |
| 2 | **DSG cascade**：只 render + DeepSeek「chosen 候選」：eos → stable_strict → 冇撞頂 → 比例 → 同 cut 有 brick 比 0.8–1.25 嘅 rejected sibling，先送 DSG。Rejected 唔使 DSG（主 arm 冇 DSG-rejected pair） | render / API call 少 3–6× | 1 h | 唔改（純 AND 次序） |
| 3 | **DSG 用 streaming**：sample 一寫入就 render+judge（`answer.py` 已有 16 thread），唔好等成批完先做；Cycles render 唔好同 sampling 擺同一張 GPU（放另一部機或者 sampling 完先做） | stage 3 幾乎完全 overlap | 1 h | 唔改 |
| 4 | **Labeling 離開 sampling loop**：`_attempt_record` + `_is_stable` 丟去 1 個 CPU process（傳 `full` txt，child 自己 build BrickStructure + Gurobi），worker 即刻開下一個 sample；row 喺 label 返嚟先寫 | 每 worker +5–25%（GPU 未滿先有用） | 1–2 h | 唔改（seed = f(sid)，label 同一 code） |
| 4b | 零 code 版：GPU 未滿、VRAM 夠就加 1–2 個 worker 填 gap | 同上 | 0 | 唔改 |
| 5 | `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` 每個 worker（防 CPU oversubscription；batch-1 sampler 係 CPU/launch bound） | 0–20%，視乎 #0 | 1 min | 唔改（sampling 喺 GPU） |
| 6 | **Claim 改 per-sample**（`{prefix_id}_{j}.claim`，唔再一個 worker 包晒 N 個）。Pilot 得 30–50 cut × N=4–6、每個 ~40–80 s → 尾段得一兩個 worker 做嘢 | pilot wall-clock −10–20% | 15 min | 唔改（seed 只睇 sid）；event log 次序變但內容同 |
| 7 | **兩部機分 cut pool**：`--share 0/2` / `1/2`（queue dir 本身分機）。West harvest 一停就轉做 FVB resample | ~2× | 0 | 唔改 |
| 8 | **dev131 eval 拆 share**：`run_baseline` 每個 caption 自己 `set_seed(42)` → 拆機 / 拆 worker output 一樣。4 個 model × 131 可以兩部機並行 | 2–4× | 0–30 min | 唔改 |
| 9 | Training：(a) **確認 box 上 `train_dpo.py` 有 `--precompute_ref_log_probs`**——mount 版冇呢個 arg，argparse 會即死（`trainA.sh` 有用）；(b) VRAM 夠就關 `gradient_checkpointing`（~1.3×）；(c) train 同 sampling 唔好同一張卡同時跑 | 1.2–1.4×；pilot pair 少，train 本身幾分鐘 | 15 min | (b) 唔改數學 |

## 唔建議（或有條件）
- **KV prefix fork（N 個 sibling 共用 prefix cache）**：prefix prefill 一個 sample 得 1 次 forward（~20–50 ms），sample 要 40–80 s → <0.1%。唔值得。
- **CUDA MPS**：多個 batch-1 process 可能 +10–30%，kernel 同一套，數值唔變；但要重開 worker，只喺 pilot 開波前做，而且要 #0 顯示 GPU util 未滿。可選。
- **Gurobi `Threads=1`**：⚠ 可能改 label。多 thread 預設 concurrent LP，單 thread 用 dual simplex，degenerate LP 會揀唔同 vertex → per-brick stress 邊界 case 會變（tol0 vs 1e-6 已經見過 .542 vs .649 咁敏感）。要用就 pilot 同 full 由頭到尾都用，唔好中途轉。
- **Batched sibling sampling（B = N 行一齊 forward）**：理論最大（fp32 batch-1 係讀 weight bound，B=4 forward 成本≈B=1 → 2–4×）。但 0.5–1 日工 + **破壞 exact seed replay**（分佈同、output 唔同，acceptance test 要改做分佈測試），pilot / full 要一齊用。Freeze 前唔建議；只有 pilot 過 gate 而 yield 係瓶頸先考慮，而且要喺 full run 前決定。
- **再加 early stop**：rejected 規定要 eos 全 suffix → 唔可以殺「睇落會 fail」嘅 branch（會 bias rejected 集）。現有 height stop 保留。
- bf16 sampling、constrained decoding：禁止（改分佈）。

## 建議次序
Pilot 開波前：#0 → #1、#2、#6（15 min 改動、唔改 output）→ #5 → 睇 #0 決定 #4b / MPS。#3、#7、#8 照排程用。#4 code 版只喺 full run 前、pilot 數據顯示 GPU 未滿先做。
