# Setup (do the "your hands" steps first — they have wait times)

## 0. Things only you can do (start now, they can take hours)
| # | What | Why / wait |
|---|------|-----------|
| 1 | **HF access to `meta-llama/Llama-3.2-1B-Instruct`**: open the model page, accept the license. Then make a *read* token at huggingface.co/settings/tokens. | BrickGPT downloads it. Approval is usually minutes, sometimes hours. |
| 2 | **Gurobi WLS Academic license**: gurobi.com → register with your andrew email → *Licenses → Request → "WLS Academic"* (request it while on CMU network / CMU VPN, academic check is IP-based) → open the WLS portal (license.gurobi.com) → *API Keys → Create* → download `gurobi.lic`. | Works on AWS/containers (needs outbound internet). The pip `gurobipy` default license is size-limited (2000 vars/constraints) and fails on real builds. |
| 3 | **AWS G-instance quota**: Service Quotas → EC2 → *"Running On-Demand G and VT instances"* → request ≥ 8 vCPU (one g5.2xlarge). For spot also *"All G and VT Spot Instance Requests"*. Region: us-east-1 or us-east-2. | New accounts often have 0 → launch fails. Approval can take hours–1 day. **If not approved today, use Colab/Kaggle for the pilot.** |
| 4 | Tell me: **is there a team GitHub repo already?** (Megha may have one for replication.) | So we don't create a second one. |

`gurobi.lic` looks like this (never commit it; `.gitignore` already blocks `*.lic`):
```
WLSACCESSID=...
WLSSECRET=...
LICENSEID=...
```

## 1. Install (any machine)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # uv
cd brickgpt-project
uv python install 3.11
uv sync                                                 # installs brickgpt (pinned commit) + trl/peft/...
export HF_TOKEN=hf_xxx                                  # step 0.1
export GRB_LICENSE_FILE=$HOME/gurobi.lic                # step 0.2
uv run python -c "import gurobipy as gp; m=gp.Model(); print('gurobi ok')"   # should print WLS banner
uv run python -m brickrl.smoke_test                     # 1 build RB off + 1 build RB on, with seconds
```
Rendering (`bpy`, ImportLDraw, LDraw parts) is **not** needed for Ivan's part; Elwin/Megha handle renders.

## 2. AWS g5.2xlarge notes
- AMI: *Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu 22.04)*. 1× A10G 24 GB, 8 vCPU, ~$1.21/h on-demand, ~$0.85/h spot (us-east-1, check console).
- Disk: 100 GB gp3 is enough (model ~2.5 GB, data small).
- Copy files: `scp -i key.pem gurobi.lic ubuntu@<ip>:~/` then run `scripts/setup_g5.sh`.
- Run long jobs inside `tmux` so SSH drops don't kill them; scripts append JSONL per row and resume.
- **Stop the instance when idle** (stopped = only EBS cost). Budget alerts, billing alarm and auto-stop: see `AWS_SAFETY.md` (do it before the first launch).
- Spot can be reclaimed: that's why every script is resumable (`--shard/--num_shards` too for 2–3 instances).
- Gurobi is CPU-bound: 8 vCPU on g5.2xlarge; don't run more than ~2 generation processes per instance.

## 3. Pilot on Colab/Kaggle (fallback if AWS quota isn't approved today)
T4 16 GB is enough for 1B inference and LoRA DPO with small batch. Upload `gurobi.lic`, set `GRB_LICENSE_FILE`, `pip install git+https://github.com/AvaLovelace1/BrickGPT.git@9c53c7c trl peft datasets` (bpy may fail on Colab's Python; if so `pip install --no-deps` brickgpt and install torch/transformers/peft/gurobipy/numpy<2 by hand — rendering isn't needed).
