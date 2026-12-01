#!/bin/bash
# Batch judge during the BoN full run (AI-generated, Claude, 2026-12-01). usage: bash bon_batch.sh NN
# Syncs both boxes' samples/clip/renders via S3, builds pairs, DeepSeek abs + pairwise, decide, sheets.
set -e
SP=/tmp/claude-0/-home-user/c0a5566c-2297-5645-af74-63c449b3bb88/scratchpad
B=$SP/bon; L=$SP/full; O=/mnt/project-files/brickgpt-project/bon/full/batch_$1
mkdir -p $L $O
for box in east west; do
  cat > $SP/sync_$box.sh <<EOS
cd ~/brickgpt-project && aws s3 sync bon/ep2/ s3://$BRICKGPT_BUCKET/bon/ep2/sync_$box/ --only-show-errors --exclude '*' --include 'samples_*_w*.jsonl' --include 'clip.jsonl' --include 'gt_clip.jsonl' --include 'renders/bon/*.png' --include 'renders/gt/*.png' && echo synced
EOS
  /home/user/brun.sh $box $SP/sync_$box.sh 600 | tail -1
  aws s3 sync s3://$BRICKGPT_BUCKET/bon/ep2/sync_$box/ $L/$box/ --only-show-errors
  mkdir -p $L/renders/bon $L/renders/gt
  cp -n $L/$box/renders/bon/*.png $L/renders/bon/ 2>/dev/null || true
  cp -n $L/$box/renders/gt/*.png $L/renders/gt/ 2>/dev/null || true
done
python3 - $L $B/prefix_pool.jsonl <<'EOP'
import json,sys,glob
L,pp=sys.argv[1:]; pool={json.loads(l)["prefix_id"] for l in open(pp)}
host={"east":"ip-172-31-76-207","west":"ip-172-31-37-51"}; seen=set(); n=0
with open(f"{L}/samples_merged.jsonl","w") as f:
    for box,h in host.items():
        for fn in sorted(glob.glob(f"{L}/{box}/samples_{h}_w*.jsonl")):
            for l in open(fn):
                try: r=json.loads(l)
                except Exception: continue
                if r["prefix_id"] in pool and r["sample_id"] not in seen:
                    seen.add(r["sample_id"]); f.write(l if l.endswith("\n") else l+"\n"); n+=1
print("merged samples", n)
EOP
S=$L/samples_merged.jsonl; C=$(ls $L/*/clip.jsonl 2>/dev/null); G=$(ls $L/*/gt_clip.jsonl 2>/dev/null)
python $B/bon_pairs.py --samples $S --clip $C --gt_clip $G --pool $B/prefix_pool.jsonl --out_dir $L/pairs \
  --abs_clip_floor 0 --gt_clip_slack 0.02 --max_ratio 1.75 > $L/pairs.log 2>&1
cp $L/pairs/summary.json $O/pairs_summary.json
export BON_JUDGE_MODE=low
python $B/bon_judge.py abs --samples $S --pool $B/prefix_pool.jsonl --renders $L/renders/bon --gt_renders $L/renders/gt \
  --abs $L/judge_abs.jsonl --out $L/judge_abs.new --workers 20 && mv $L/judge_abs.new $L/judge_abs.jsonl
P="$L/pairs/train_mix.jsonl $L/pairs/heldout_guard.jsonl"
python $B/bon_judge.py deepseek --pairs $P --pool $B/prefix_pool.jsonl --renders $L/renders/bon --gt_renders $L/renders/gt \
  --out $L/judge_pair.jsonl --workers 20 > $L/judge_pair.log
python $B/bon_judge.py decide --pairs $P --pool $B/prefix_pool.jsonl --abs $L/judge_abs.jsonl --judge $L/judge_pair.jsonl --out_dir $O
cp $L/judge_abs.jsonl $L/judge_pair.jsonl $O/
python - $O <<'EOP'
import json,random,sys
o=sys.argv[1]; d=[json.loads(l) for l in open(f"{o}/decided.jsonl")]
random.seed(int(o[-2:]))
import glob,os
prev=set(); preve=set()
for g in glob.glob(os.path.dirname(o)+"/batch_*/audit_pairs.jsonl"):
    if not g.startswith(o+"/"): prev|={json.loads(l)["pair_id"] for l in open(g)}
for g in glob.glob(os.path.dirname(o)+"/batch_*/escalate_new.jsonl"):
    if not g.startswith(o+"/"): preve|={json.loads(l)["pair_id"] for l in open(g)}
kd=[x for x in d if x["judge_decision"] in ("keep","drop") and x["pair_id"] not in prev]
with open(f"{o}/escalate_new.jsonl","w") as f:
    for x in d:
        if x["judge_decision"]=="escalate" and x["pair_id"] not in preve: f.write(json.dumps(x)+"\n")
json.dump(None,open("/dev/null","w"))
with open(f"{o}/audit_pairs.jsonl","w") as f:
    for x in random.sample(kd,min(10,len(kd))): f.write(json.dumps(x)+"\n")
EOP
python $B/bon_judge.py sheets --pairs $O/audit_pairs.jsonl --pool $B/prefix_pool.jsonl --renders $L/renders/bon --gt_renders $L/renders/gt --out_dir $O/sheets_audit --per_sheet 5 || true
[ -s $O/escalate_new.jsonl ] && python $B/bon_judge.py sheets --pairs $O/escalate_new.jsonl --pool $B/prefix_pool.jsonl --renders $L/renders/bon --gt_renders $L/renders/gt --out_dir $O/sheets_escalate --per_sheet 5 || true
echo BATCH_OK $1
