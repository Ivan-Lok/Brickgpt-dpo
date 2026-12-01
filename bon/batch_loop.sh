#!/bin/bash
# Auto batch judge every 15 min until 02:50Z; exit early (wakes the bon thread) on ALARM.
SP=/tmp/claude-0/-home-user/c0a5566c-2297-5645-af74-63c449b3bb88/scratchpad
n=2; sleep 600
while [ $(date -u +%s) -lt $(date -u -d '2026-12-01T02:50:00Z' +%s) ]; do
  NN=$(printf %02d $n); O=/mnt/project-files/brickgpt-project/bon/full/batch_$NN
  bash $SP/bon/bon_batch.sh $NN > $SP/full/batch_$NN.log 2>&1 || { echo "ALARM batch $NN failed"; tail -5 $SP/full/batch_$NN.log; exit 1; }
  python3 - $O <<'EOP' || exit 1
import json,sys
o=sys.argv[1]; d=[json.loads(l) for l in open(f"{o}/decided.jsonl")]
n=len(d); k=sum(x["judge_decision"]=="keep" for x in d); e=sum(x["judge_decision"]=="escalate" for x in d)
s=json.load(open(f"{o}/decide_summary.json"))
line=f"{o[-8:]} pairs {n} keep {k} esc {e} prompts {s['prompts']} prompts_esc {s['prompts_escalated']}"
print(line, flush=True); open(f"{o}/../batch_log.txt","a").write(line+"\n")
if n>=20 and (k/n<0.5 or e/n>0.4): print("ALARM keep rate low / escalate high"); sys.exit(1)
EOP
  n=$((n+1)); sleep 900
done
echo LOOP_DONE
