#!/usr/bin/env bash
# setup_render_env.sh (AI-generated, 2026-11-30; Ivan to review). Separate render + CLIP/DINO environment on a GPU box
# that already has the training env at ~/brickgpt-project. The training venv is only read (for matching versions).
#
#   bash clip_eval/setup_render_env.sh && source ~/render_deps/render_env.sh
#
# Public downloads (sizes checked 2026-11-30):
#   LDraw complete.zip                  library.ldraw.org                           137 MB (-> ~/ldraw)
#   ImportLDraw @026a8c0 (+ LFS *.exr)  github.com/AvaLovelace1/ImportLDraw          ~62 MB + LFS textures
#   CLIP ViT-B-32.pt (openai-clip)      openaipublic.azureedge.net                   354 MB (CLIPScore)
#   openai/clip-vit-base-patch32        huggingface.co                              605 MB (CLIP image similarity)
#   facebook/dinov2-base                huggingface.co                              346 MB (DINOv2 image similarity)
#   pip: torch (same version as the training env, hard-linked from the uv cache), torchvision, numpy 1.26.4,
#        bpy 4.4.0 (ImportLDraw uses ShaderNodeSeparateHSV, gone in Blender 5.0; the official repo asks bpy>=4.4),
#        pillow, openai-clip 1.0.1 (one import patched), gurobipy + networkx (so brickgpt imports; no licence)
set -euo pipefail
PROJ=${PROJ:-$HOME/brickgpt-project}
ENV=${ENV:-$HOME/render_env}
DEPS=${DEPS:-$HOME/render_deps}          # holds ImportLDraw/ (on PYTHONPATH) and render_env.sh
LDRAW=${LDRAW:-$HOME/ldraw}
MIN_FREE_GB=${MIN_FREE_GB:-4}
export PATH=$HOME/.local/bin:$PATH HF_HOME=${HF_HOME:-$HOME/hf_cache}
LDRAW_URL=https://library.ldraw.org/library/updates/complete.zip
ILD_REPO=AvaLovelace1/ImportLDraw
ILD_SHA=026a8c0d5d8c1af17bde3e6e960ff8c0308db38f      # submodule pin of BrickGPT-experiments @7c3cce4
# The pinned commit has no loadldraw/background.exr (BrickGPT's README says to add it). The same author's fork keeps it
# in Git LFS on master; fetched by commit and checked against that LFS pointer (sha256, size 61,727,090 bytes).
BG_COMMIT=6f9d51e96823f5350d0a67e05fbb4871d8597a44
BG_SHA=83f78d60aae13a35c8ffcc814719d1402eec92f82033ccdde8cd8003ad06ed86
BRICKGPT="brickgpt @ git+https://github.com/AvaLovelace1/BrickGPT.git@9c53c7cb65f9de0df89562cc74b2d2e270fbcab4"

free_gb=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge "$MIN_FREE_GB" ] || { echo "need >= $MIN_FREE_GB GB free under \$HOME, have $free_gb GB"; exit 1; }
ver() { "$PROJ/.venv/bin/python" -c "import importlib.metadata as m; print(m.version('$1').split('+')[0])"; }
TORCH=$(ver torch); TRANSFORMERS=$(ver transformers); GUROBI=$(ver gurobipy)
echo "matching training env: torch $TORCH, transformers $TRANSFORMERS, gurobipy $GUROBI"

# --no-config: otherwise uv reads the training project's pyproject.toml, whose override forces numpy 2 (bpy needs < 2).
[ -x "$ENV/bin/python" ] || uv venv --no-config --python 3.11 "$ENV"
uv pip install --no-config --python "$ENV/bin/python" "torch==$TORCH" torchvision "numpy==1.26.4" "bpy==4.4.0" pillow \
  "transformers==$TRANSFORMERS" "openai-clip==1.0.1" ftfy regex tqdm packaging \
  "gurobipy==$GUROBI" networkx
uv pip install --no-config --python "$ENV/bin/python" --no-deps "$BRICKGPT"
# openai-clip 1.0.1 does "from pkg_resources import packaging", which current setuptools (required by torch) no longer
# provides. Patch that one import in this env only (sed -i writes a new file, so the shared uv cache is untouched).
CLIP_PY=$("$ENV/bin/python" -c "import importlib.util, os; print(os.path.join(os.path.dirname(importlib.util.find_spec('clip').origin), 'clip.py'))")
sed -i 's/^from pkg_resources import packaging$/import packaging.version/' "$CLIP_PY"
! grep -q "pkg_resources" "$CLIP_PY" || { echo "$CLIP_PY still imports pkg_resources"; exit 1; }

mkdir -p "$DEPS"
if [ ! -f "$LDRAW/parts/3001.dat" ]; then                           # 3001 = the 2x4 brick
  [ ! -e "$LDRAW" ] || { echo "$LDRAW exists but has no parts/3001.dat: not touching it"; exit 1; }
  curl -fL --retry 3 -o "$DEPS/complete.zip" "$LDRAW_URL"
  tmp=$(mktemp -d "$DEPS/unzip.XXXX")
  "$ENV/bin/python" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$DEPS/complete.zip" "$tmp"
  mv "$tmp/ldraw" "$LDRAW" && rmdir "$tmp"
fi
[ -f "$LDRAW/parts/3001.dat" ] || { echo "LDraw library incomplete"; exit 1; }

ILD="$DEPS/ImportLDraw"
[ -d "$ILD/.git" ] || GIT_LFS_SKIP_SMUDGE=1 git clone --quiet "https://github.com/$ILD_REPO.git" "$ILD"
GIT_LFS_SKIP_SMUDGE=1 git -C "$ILD" checkout --quiet "$ILD_SHA"
[ "$(git -C "$ILD" rev-parse HEAD)" = "$ILD_SHA" ] || { echo "ImportLDraw is not at $ILD_SHA"; exit 1; }
if git lfs version >/dev/null 2>&1; then
  git -C "$ILD" lfs pull
else   # no git-lfs on the box: fetch each LFS object over HTTPS and verify it against the pointer's sha256 and size
  "$ENV/bin/python" - "$ILD" "$ILD_REPO" "$ILD_SHA" <<'PY'
import hashlib, subprocess, sys, urllib.parse, urllib.request
from pathlib import Path
root, repo, sha = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
files = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, text=True, check=True).stdout.split("\0")
n = 0
for rel in filter(None, files):
    p = root / rel
    if not p.is_file() or p.stat().st_size > 1024:
        continue
    head = p.read_bytes()
    if not head.startswith(b"version https://git-lfs.github.com/spec/v1"):
        continue
    meta = dict(line.split(" ", 1) for line in head.decode().splitlines() if " " in line)
    oid, size = meta["oid"].split(":", 1)[1], int(meta["size"])
    url = f"https://media.githubusercontent.com/media/{repo}/{sha}/{urllib.parse.quote(rel)}"
    data = urllib.request.urlopen(url, timeout=300).read()
    if len(data) != size or hashlib.sha256(data).hexdigest() != oid:
        sys.exit(f"LFS object mismatch: {rel}")
    p.write_bytes(data); n += 1
print(f"fetched and verified {n} LFS files")
PY
fi

BG="$ILD/loadldraw/background.exr"
if ! echo "$BG_SHA  $BG" | sha256sum -c --quiet >/dev/null 2>&1; then
  curl -fL --retry 3 -o "$DEPS/background.exr.part" "https://media.githubusercontent.com/media/$ILD_REPO/$BG_COMMIT/loadldraw/background.exr"
  echo "$BG_SHA  $DEPS/background.exr.part" | sha256sum -c --quiet || { echo "background.exr does not match its LFS pointer"; exit 1; }
  mv "$DEPS/background.exr.part" "$BG"
fi
echo "background.exr ok ($BG_SHA)"

cat > "$DEPS/render_env.sh" <<EOF
# source this before running clip_eval/render_all.py and metrics.py
source "$ENV/bin/activate"
export LDRAW_LIBRARY_PATH="$LDRAW"
export PYTHONPATH="$DEPS\${PYTHONPATH:+:\$PYTHONPATH}"
export HF_HOME="$HF_HOME"
EOF
source "$DEPS/render_env.sh"
python - <<'PY'
import bpy, ImportLDraw, clip, torch
from transformers import AutoImageProcessor, AutoModel
clip.load("ViT-B/32", device="cpu", jit=False)                      # downloads ViT-B-32.pt
for m in ("openai/clip-vit-base-patch32", "facebook/dinov2-base"):
    AutoImageProcessor.from_pretrained(m, use_fast=True); AutoModel.from_pretrained(m)
print("ok: bpy", bpy.app.version_string, "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
PY
df -h --output=avail "$HOME" | tail -1
echo "next: source $DEPS/render_env.sh && python clip_eval/render_all.py --only gt --limit 3   # smoke test"
