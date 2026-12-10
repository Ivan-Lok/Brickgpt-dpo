# Backup baseline on Kaggle (free T4) — No RS / no RB, 250 prompts

No Gurobi needed for generation in this setting (no rollback). Stability is labelled afterwards (Elwin's eval, CPU).

## Once
1. kaggle.com → Create → New Notebook. Right panel: **Accelerator = GPU T4 x2**, **Internet = On**
   (Internet needs a phone-verified Kaggle account).
2. Add-ons → Secrets → add `HF_TOKEN` (your HF read token; Llama-3.2 access must be approved).
3. Upload this `project/` folder: zip it on the Mac (`cd ~/Desktop/Development/26F-10423 && zip -r project.zip project -x 'project/data/*.jsonl'`)
   → notebook right panel → Add Input → Upload → Dataset, name it `brickrl`.
   (If we have a team GitHub repo by then, just `git clone` it instead.)

## Cells
```python
# 1. install (no bpy/rendering needed)
!pip -q install --no-deps "git+https://github.com/AvaLovelace1/BrickGPT.git@9c53c7cb65f9de0df89562cc74b2d2e270fbcab4"
!pip -q install gurobipy peft
```
```python
# 2. token + code
import os, sys, glob
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
src = glob.glob("/kaggle/input/**/src/brickrl", recursive=True)[0]
!cp -r {os.path.dirname(os.path.dirname(src))} /kaggle/working/project
%cd /kaggle/working/project
sys.path.insert(0, "src")
os.environ["PYTHONPATH"] = "src"
```
```python
# 3. timing test (20 prompts) -> read the avg s/build line
!python -m brickrl.run_baseline --setting norsnorb --out runs/norsnorb_250_s42 --limit 20
```
```python
# 4. full run (resumes; skips the 20 already done). Kaggle sessions cap at 12 h.
!python -m brickrl.run_baseline --setting norsnorb --out runs/norsnorb_250_s42
```
```python
# 5. download results
!cd runs && zip -qr norsnorb_250_s42.zip norsnorb_250_s42
# then Output panel (right) -> download runs/norsnorb_250_s42.zip, send to Elwin
```

Tip: T4 x2 = two GPUs. To halve wall time, run two shards in two notebooks/sessions? Simpler: one run is fine;
if avg > 60 s/build, stop at whatever n finishes by ~8pm and report that n.
Log for Section 7: GPU = Kaggle T4 (16 GB), hours = seconds_total_new / 3600 from run_meta.json, cost-equivalent ≈ $0.35–0.50/h (T4 on-demand on a cloud price sheet).
