"""Run ON THE BOX (needs brickgpt + Gurobi): stability of rejected / chosen / LLM repair for every case json.
usage (box, in ~/brickgpt-project): uv run --no-sync python gurobi_check.py cases.json > gurobi_out.json
cases.json = {id: {"prefix_txt","rejected_txt","chosen_txt","repair_txt"}} (make with run_gurobi.sh)."""
import json, sys
import numpy as np
from brickgpt.data import BrickStructure
d = json.load(open(sys.argv[1])); out = {}
for k, v in d.items():
    p = v["prefix_txt"] if v["prefix_txt"].endswith("\n") or not v["prefix_txt"] else v["prefix_txt"] + "\n"
    out[k] = {}
    for name in ["rejected", "chosen", "repair"]:
        t = p + v[f"{name}_txt"]
        if not v[f"{name}_txt"].strip():
            out[k][name] = None; continue
        b = BrickStructure.from_txt(t); s = b.stability_scores()
        out[k][name] = dict(n=len(b), max_score=round(float(np.max(s)), 4), stable=bool(np.max(s) < 1))
print(json.dumps(out))
