#!/bin/bash
# usage: bash run_gurobi.sh <run dir>   (from a cloud thread with AWS env vars; uses tools/boxctl.sh from brickgpt-nightwatch PR #1)
set -e; RUN=$(cd "$1"; pwd); HERE=$(cd $(dirname $0); pwd); T=${BOXCTL:-/tmp/nw/tools/boxctl.sh}
python3 -c "
import json,glob,os
d={}
for f in glob.glob('$RUN/*.json'):
    if f.endswith('summary.json') or f.endswith('gurobi.json'): continue
    r=json.load(open(f)); d[str(r['id'])]={k:r[k] for k in ['prefix_txt','rejected_txt','chosen_txt','repair_txt']}
json.dump(d,open('/tmp/_cases.json','w')); print(len(d),'cases')"
FORCE=1 bash $T put /tmp/_cases.json east /home/ubuntu/pilot_llm/cases.json >/dev/null
FORCE=1 bash $T put $HERE/gurobi_check.py east /home/ubuntu/pilot_llm/gurobi_check.py >/dev/null
bash $T run east 'cd ~/brickgpt-project && GRB_LICENSE_FILE=$HOME/gurobi.lic timeout 550 ~/.local/bin/uv run --no-sync python ~/pilot_llm/gurobi_check.py ~/pilot_llm/cases.json 2>/dev/null | tail -1 > ~/pilot_llm/gurobi_out.json; wc -c ~/pilot_llm/gurobi_out.json' 580
bash $T get east /home/ubuntu/pilot_llm/gurobi_out.json $RUN/gurobi.json >/dev/null; cat $RUN/gurobi.json
