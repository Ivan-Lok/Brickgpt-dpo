#!/usr/bin/env bash
# One-shot setup on a fresh g5.2xlarge (Deep Learning AMI, Ubuntu 22.04). (AI-generated boilerplate)
# Usage: HF_TOKEN=hf_xxx bash scripts/setup_g5.sh     (gurobi.lic already copied to ~/)
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN}"
[ -f "$HOME/gurobi.lic" ] || { echo "copy gurobi.lic to ~/ first"; exit 1; }

sudo apt-get update -y && sudo apt-get install -y tmux git libxrender1 libxi6 libxkbcommon0 libsm6 libgl1
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

grep -q GRB_LICENSE_FILE ~/.bashrc || cat >> ~/.bashrc <<RC
export PATH="\$HOME/.local/bin:\$PATH"
export GRB_LICENSE_FILE=\$HOME/gurobi.lic
export HF_TOKEN=$HF_TOKEN
export HF_HOME=\$HOME/hf_cache
RC
export GRB_LICENSE_FILE=$HOME/gurobi.lic HF_HOME=$HOME/hf_cache

uv python install 3.11
uv sync
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run python -c "import gurobipy as gp; gp.Model(); print('gurobi ok')"
uv run python -c "import torch; print('cuda', torch.cuda.is_available())"
echo "Next: sudo bash scripts/auto_shutdown.sh install   (see AWS_SAFETY.md)"
echo "Then: tmux new -s run; uv run python -m brickrl.smoke_test"
