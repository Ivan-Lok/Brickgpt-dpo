# EC2 step-by-step 中文版（Ivan 用）

> 對應英文版：`EC2_RUNBOOK.md`（技術細節、code review findings 都喺嗰度）。呢份係「跟住撳」版。
> 每一步：☐ 做咩 → 💻 打咩 command → ✅ 應該見到咩 → ❌ 唔係咁點算。
> 🛑 = 要 **Megha + 你自己寫嘅 code**（`rollback_logger.py` / `build_pairs.py`），未寫好就停喺嗰度。
> 💰 = 開始俾錢。

---

## 成個流程一眼睇晒

| Part | 做咩 | 喺邊 | 要幾耐 | 錢 | 卡唔卡 🛑 |
|---|---|---|---|---|---|
| 0 | 本地準備 + CPU dry run | Mac | 30 min | $0 | 唔卡 |
| 1 | AWS 安全網（budget + auto-stop） | AWS console | 20 min | $0 | 唔卡 |
| 2 | 開 EC2 + install | EC2 | 40 min | ~$1 | 唔卡 |
| 3 | **Session 1：唔使 logger 都做到嘅 GPU test** | EC2 | ~1.5 h | ~$2 | 唔卡 |
| 4 | Pilot rollback data（42 captions） | EC2 | 45 min | ~$1 | 🛑 logger |
| 5 | Pairs + DPO pilot + 第一個 Stable@1 對比 | EC2 | 1.5 h | ~$2 | 🛑 build_pairs |
| 6 | 過夜收 data（~1k pairs） | EC2 | 6–10 h | $8–15 | 🛑 |
| 7 | Train 晒所有 variants + eval | EC2 | ~12 h | $15–20 | 🛑 |

**重點：** Part 0–3 而家即刻做得，做完你會有**真嘅 A10G 數字**（s/build、Stable@1 baseline、DPO memory）。Part 4 之後要等 logger。

---

## Part 0：Mac 本地準備（$0）

☐ **0.1 Sync 環境**
```bash
cd ~/Desktop/Development/26F-10423/project
uv sync
```
✅ 冇 error，最尾見到 `Installed ... packages`
❌ `allow-direct-references` error → 你個 `pyproject.toml` 係舊版，同我講

☐ **0.2 CPU dry run（唔使 GPU、唔使 HF）**
```bash
GRB_LICENSE_FILE=~/gurobi.lic uv run python scripts/cpu_dryrun.py
```
✅ 最尾 `ALL PASSED`，而且 **step 2 係 PASS**（唔係 SKIP）
❌ step 2 `SKIP ... size-limited license` → `gurobi.lic` 唔喺 `~/` 或者路徑錯：`ls ~/gurobi.lic`
❌ step 2 `WLS ... license error` → 去 license.gurobi.com 睇個 WLS license 仲 valid 唔 valid

☐ **0.3 Access check（每樣之前都卡過我哋）**
```bash
uv run python -c "from huggingface_hub import whoami; print(whoami()['name'])"
```
- ☐ 打開 huggingface.co/meta-llama/Llama-3.2-1B-Instruct：見唔見到 "You have been granted access"？
  - 見到 → EC2 用 `M=AvaLovelace/BrickGPT`
  - 見唔到 → EC2 用 mirror（Part 2.5 會教），**report 要寫明**
- ☐ AWS console → Service Quotas → EC2 → "Running On-Demand G and VT instances" ≥ **8**

☐ **0.4 揀 training captions（要 HF，喺 Mac 做）**
```bash
uv run python -m brickrl.select_captions --n 60   --out data/captions_pilot.jsonl --seed 0
uv run python -m brickrl.select_captions --n 1100 --out data/captions_1100.jsonl  --seed 1
```
✅ 印 `columns: [...]` 同 `wrote 42 captions over 21 categories`（第二個 ~1092）
❌ `Columns [...] not found` → 將印出嚟嘅 column 名話我知，改 `COLS`

☐ **0.5 🛑 Team code**：`rollback_logger.py` + `build_pairs.py` + `tests/test_pairs.py`
提示喺 `EC2_RUNBOOK.md` Stage 0 第 4 點。最重要嘅 acceptance test：**同一個 seed，你個 LoggingBrickGPT 出嘅 final bricks 要同原版 BrickGPT 一模一樣。**
（未寫好都可以照做 Part 1–3。）

---

## Part 1：AWS 安全網（$0，**開機之前一定要做**）

跟 `AWS_SAFETY.md`，最少做晒呢三樣：
- ☐ **A. Budget** $300（或者你同 Megha 各 $150），50% / 80% / forecast 100% email
- ☐ **B. Billing alarm** $150 / $250（region 揀 **us-east-1**，記得撳 SNS confirm email）
- ☐ **C1. Launch settings**：Shutdown behavior = **Stop**；Termination protection = **On**

---

## Part 2：開 EC2 + install（💰 ~$1）

☐ **2.1 Launch instance**（console → EC2 → Launch instance）
- Name：`brickgpt-ivan`
- AMI：**Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu 22.04)**
- Instance type：**g5.2xlarge**（第一次用 on-demand，唔好用 spot）
- Key pair：create 一個 → download `.pem` → `chmod 400 ~/Downloads/brickgpt.pem`
- Security group：SSH 22，source = **My IP**
- Storage：**100 GB gp3**
- Advanced：Shutdown behavior **Stop**，Termination protection **Enable**

✅ Console 見到 `Running`，抄低 Public IPv4（下面叫 `<ip>`）
❌ `You have requested more vCPU capacity than your current vCPU limit` → quota 未批（0.3）

☐ **2.2 Copy license + code 上去**（喺 **Mac** 打）
```bash
KEY=~/Downloads/brickgpt.pem; IP=<ip>
scp -i $KEY ~/gurobi.lic ubuntu@$IP:~/
cd ~/Desktop/Development/26F-10423
rsync -av -e "ssh -i $KEY" --exclude .venv --exclude '__pycache__' --exclude runs project/ ubuntu@$IP:~/brickgpt-project/
```
（如果 team repo 已經 push 好，都可以喺 EC2 `git clone`。）

☐ **2.3 SSH 入去 + setup**
```bash
ssh -i $KEY ubuntu@$IP
cd ~/brickgpt-project
HF_TOKEN=hf_xxx bash scripts/setup_g5.sh
```
✅ 最尾三行：`NVIDIA A10G, ~23000 MiB`、`gurobi ok`（上面有 **WLS** 字眼，唔係 "Restricted license"）、`cuda True`
❌ `cuda False` → `nvidia-smi` 睇 Driver Version，要 **≥ 580**（torch 2.15 = CUDA 13）。唔夠就話我知，我改 lock 用 CUDA 12 版 torch
❌ `Restricted license` → `echo $GRB_LICENSE_FILE`，`ls ~/gurobi.lic`

☐ **2.4 開 auto-stop**
```bash
sudo bash scripts/auto_shutdown.sh install
bash scripts/auto_shutdown.sh status
```
✅ 見到 idle counter。之後想停低睇 code 唔想佢熄機：`touch ~/KEEP_ALIVE`
（第一次用建議做一次 2 分鐘真熄機測試，見 `AWS_SAFETY.md` C2。）

☐ **2.5 揀 model**（今日之後每個 command 都用 `$M`）
```bash
# Llama access 有批：
echo 'export M=AvaLovelace/BrickGPT' >> ~/.bashrc
# 冇批：先 merge 一次（~3 min）
uv run python scripts/make_merged.py --out ~/brickgpt_merged && echo 'export M=~/brickgpt_merged' >> ~/.bashrc
source ~/.bashrc; echo $M
```
✅ `saved merged model -> /home/ubuntu/brickgpt_merged`
❌ `401` / `gated repo` → 你揀錯咗 option，用 mirror 嗰行

☐ **2.6 開 tmux**（SSH 斷咗都唔會殺你個 job）
```bash
tmux new -s run        # 斷咗之後：tmux attach -t run
```

---

## Part 3：Session 1，唔使 logger 都做到（💰 ~$2，**一定有結果睇**）

☐ **3.1 CPU dry run 喺 EC2 再行一次**（1 min）
```bash
uv run python scripts/cpu_dryrun.py
```
✅ `ALL PASSED`，step 2 = PASS

☐ **3.2 Smoke test：真 BrickGPT，1 個 build RB off + 1 個 RB on**（~3–5 min）
```bash
uv run python -m brickrl.smoke_test --model $M
```
✅ 兩行，例如 `[RB=off] 25.3s bricks=80 ... device=cuda` 同 `[RB=on] ... stable=True`
📝 **抄低兩個秒數。**

☐ **3.3 Baseline Stable@1，first 50 prompts，3 個 process 一齊跑**（~25 min on A10G；實測 24.5 min，~29 s/build effective；250 prompts ≈ 2 h）
```bash
echo "Threads 2" > gurobi.env
for i in 0 1 2; do uv run python -m brickrl.run_baseline --setting rs --model $M --limit 50 \
   --out runs/brickgpt/rs_first50_s42 --shard $i --num_shards 3 > logs/base_$i.log 2>&1 & done
watch -n 30 'ls runs/brickgpt/rs_first50_s42/generations | wc -l; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv'
```
✅ 數到 50 就完，`Ctrl-C` 走出 watch
❌ OOM → 改用 `--num_shards 2`

☐ **3.4 計 Stable@1**（Gurobi，~2 min）
```bash
uv run python - <<'EOF'
import json, glob, statistics as st
from brickgpt.data import BrickStructure
rows = [json.load(open(f)) for f in glob.glob("runs/brickgpt/rs_first50_s42/generations/*.json")]
s = [BrickStructure.from_txt(r["output"]).is_stable() for r in rows]
print(f"n={len(rows)} Stable@1={sum(s)/len(s):.3f} mean_s/build={st.mean(r['generation_time'] for r in rows):.1f} "
      f"mean_bricks={st.mean(len(r['output'].strip().splitlines()) for r in rows):.1f}")
EOF
```
✅ **你第一個 A10G 結果。** Stable@1 大約 0.23（n=50，誤差 ±0.12 都正常；T4 250 個係 23.2%）
📝 抄低 `mean_s/build`，即係 A10G 每個 build 要幾多秒，用嚟計之後嘅錢。

☐ **3.5 DPO 真 GPU memory test（synthetic pairs，唔係結果）**（~15 min）
```bash
uv run python -m brickrl.make_synthetic_pairs --n 64 --out_dir data/synthetic --m 5 --max_bricks 200
for v in local_m5 prefix seq; do
  uv run python -m brickrl.train_dpo --model $M --pairs data/synthetic/pairs_$v.jsonl --out runs/memtest_$v \
     --max_steps 10 --no_merge --bs 4 --grad_accum 4 2>&1 | tail -3
done
```
另一個 tmux window（`Ctrl-b c`）睇：`watch -n 2 nvidia-smi`
✅ 三個都行完，第一個 loss ≈ 0.69，peak memory < 22 GB
❌ `CUDA out of memory`（多數係 seq）→ 改 `--bs 2 --grad_accum 8`，再唔得 `--bs 1 --grad_accum 16`
📝 抄低每個 variant 行得到嘅 `--bs`。

☐ **3.6 收工**
```bash
tar czf session1.tgz runs logs data/synthetic
exit
```
喺 **Mac**：
```bash
scp -i $KEY ubuntu@$IP:~/brickgpt-project/session1.tgz ~/Desktop/Development/26F-10423/project/
```
☐ Console → **Stop instance**（唔係 Terminate）
☐ 將 3.2 / 3.4 / 3.5 嘅數字填入 `EXPERIMENT_LOG.md`

---

## Part 4：Pilot rollback data（🛑 要 `rollback_logger.py`，💰 ~$1）

☐ 開返 instance（Public IP 會變）→ SSH → `tmux new -s run` → `cd ~/brickgpt-project`
☐ 將 Mac 嘅新 code sync 上去（2.2 嗰句 rsync）
☐ 先行 **acceptance test**（同 seed，logger 同原版 output 一樣）
☐ 跑 pilot：
```bash
echo "Threads 2" > gurobi.env
for i in 0 1 2; do
  uv run python -m brickrl.rollback_logger --model $M --captions data/captions_pilot.jsonl \
     --out data/rollbacks_pilot_$i.jsonl --shard $i --num_shards 3 > logs/rb_pilot_$i.log 2>&1 &
done
for i in 0 1 2; do
  uv run python -m brickrl.sample_sequences --model $M --captions data/captions_pilot.jsonl --k 4 \
     --out data/seq_pilot_$i.jsonl --shard $i --num_shards 3 > logs/seq_pilot_$i.log 2>&1 &
done
watch -n 30 'wc -l data/*pilot*.jsonl; nvidia-smi --query-gpu=memory.used --format=csv'
```
（`rollback_logger` 嘅 flags 跟你哋自己寫嘅 CLI。）
✅ rollbacks 三個 file 加埋 = 42 行；seq 三個 file 加埋 = 168 行
📝 **Gate 2**：每個 caption 幾多秒、幾多個 rollback、幾多 % 有 y_w

## Part 5：Pairs + DPO pilot + 第一個對比（🛑 要 `build_pairs.py`，💰 ~$2）

```bash
cat data/rollbacks_pilot_*.jsonl > data/rollbacks_pilot_all.jsonl
uv run python -m brickrl.build_pairs --rollbacks data/rollbacks_pilot_all.jsonl \
   --out data/pairs_local_m5_pilot.jsonl --variant local --m 5
wc -l data/pairs_local_m5_pilot.jsonl            # 📝 pairs ÷ 42 = yield per caption
head -c 1500 data/pairs_local_m5_pilot.jsonl     # 用眼睇 5 個：P 嘅尾 = y_l 嘅頭？
uv run python -m brickrl.train_dpo --model $M --pairs data/pairs_local_m5_pilot.jsonl --out runs/dpo_local_m5_pilot
for i in 0 1 2; do uv run python -m brickrl.run_baseline --setting rs --model runs/dpo_local_m5_pilot/merged \
   --limit 50 --out runs/dpo_local_m5_pilot/rs_first50_s42 --shard $i --num_shards 3 & done; wait
```
再用 3.4 段 Python，將 path 改做 `runs/dpo_local_m5_pilot/rs_first50_s42`。
✅ **兩行數字：base vs DPO-pilot 嘅 Stable@1 + mean bricks。** Pilot pairs 好少，個數會好 noisy，唔係 report 結果，但證明成條 pipeline（log → pairs → train → generate → score）通咗。
📝 用 yield 計 Part 6 要幾多 captions：`1000 ÷ yield`。

## Part 6：過夜收 data（🛑，💰 $8–15）

```bash
bash scripts/run_then_stop.sh bash -c '
  for i in 0 1 2; do uv run python -m brickrl.rollback_logger --model '"$M"' --captions data/captions_1100.jsonl \
      --out data/rollbacks_$i.jsonl --shard $i --num_shards 3 & done; wait'
```
✅ 第二朝 instance 自己 stop 咗；`logs/run_*.log` 最尾有 `exit=0`
❌ Crash 咗 → 照樣 rerun 同一句，佢會由停低嗰度繼續（resumable）

## Part 7：比較（🛑，每個 model ~$2）

每個 model：`train_dpo`（500 / 1k pairs）→ `run_baseline --setting rs`，250 prompts，3 shards → folder `runs/<model>/rs_full250_s42` → 交俾 Elwin 出 Table 2。
次序：**DPO-local m=5 @1k** 先（主要 claim，要贏 23.2%）→ DPO-prefix（BrickDPO 方法，check brick 數有冇暴漲）→ DPO-seq → RFT → m=1/20 → 冇 IoU filter。
⚠️ 要叫 Elwin 改 `aggregate.py` 嘅 glob 做 `runs/*/*/`，佢先讀到 `runs/<model>/...`。

---

## 每次開機 / 收工 checklist
- 開機：☐ `tmux attach -t run` 或 `tmux new -s run` ☐ `bash scripts/auto_shutdown.sh status`
- 收工：☐ `tar` 結果 `scp` 返 Mac ☐ Console **Stop** ☐ 填 `EXPERIMENT_LOG.md` + `AI_USE_LOG.md`
- 每 2–3 日：☐ Billing → Bills 睇真數（email 會遲 8–24 h）
