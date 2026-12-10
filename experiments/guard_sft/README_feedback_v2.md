# sft_feedback v2: commands Ivan can run himself (AI-generated, 2026-11-30)

## Why v2 (from runs/guard_harvest/diag_sft_feedback/results.txt)
v1 put the rejected brick into the context as a normal brick line, followed by `# rejected ...`, and let the notes pile up.
The model read rejected bricks as PLACED bricks. Its next try landed at z >= the rejected z 96% of the time, the accepted
brick jumped +4.4 layers on average, the guard gave up on 66% of rejection steps (18% in reject mode), and each build had
88 floating bricks.

## The v2 changes (3, nothing else)
1. The rejected brick goes inside the comment: `# rejected 2x4 (3,5,2): the part at z=2 would be left floating, support it first`.
   No line in brick format.
2. The notes do not pile up. After every rejection, the context is rebuilt as the clean prefix plus the latest note only.
3. Cap: after 3 brick notes in one step, the context goes back to clean bricks and the step continues as plain reject-mode resampling.

Training data matches this. Each fb_brick context is the prefix plus the note for the last rejected brick. Steps with more
than 3 rejections are skipped. `--fb_repeat 3` upweights the roughly 280 fb examples against the 1,982 plain ones.
Training and eval otherwise stay the same as v1 (`arm_fb.sh` → `arm_fb2.sh`): lr 2e-5, 1 epoch, 50% replay, GT NLL check,
merge, guard=feedback eval on the first 42 prompts.

Files: `src_fb2/brickrl/connectivity_guard.py`, `scripts/build_feedback_sft_v2.py`, `scripts/arm_fb2.sh`.

## Success criterion (decide before looking)
On the 42 prompts it must beat **sft_repair + guard(reject)**, the west plan's interim (c), and SFT+guard 11.9%, on
Stable@1, with floating/build no worse. If it does not, it is a negative result for the poster.

## Commands

### A. Mac: build the data (CPU, about 1 min), in ~/Desktop/Development/26F-10423/project
```bash
cd ~/Desktop/Development/26F-10423/project
mkdir -p src_fb2_mac && cp -r src/brickrl src_fb2_mac/ && cp feedback_v2/src_fb2/brickrl/connectivity_guard.py src_fb2_mac/brickrl/
cp feedback_v2/scripts/build_feedback_sft_v2.py scripts/
FB_SRC=$PWD/src_fb2_mac .venv/bin/python scripts/build_feedback_sft_v2.py \
  --events runs/guard_harvest/raw/events_small_*.jsonl.gz \
  --plain runs/guard_harvest/mix_small/train_mix.jsonl \
  --exclude_pairs runs/guard_harvest/mix_small/heldout_guard.jsonl \
  --fb_repeat 3 --out runs/guard_harvest/mix_small/fb2_mix.jsonl
grep -m3 '"fb_brick' runs/guard_harvest/mix_small/fb2_mix.jsonl | python3 -c "import sys,json; [print(repr(json.loads(l)['prefix_txt'][-160:]), '->', json.loads(l)['chosen_txt']) for l in sys.stdin]"
```
Check: the stats show fb_brick of about 200 to 280 and fb_eos of about 210. The prefix tail ends with a single
`# rejected WxH (x,y,z): ...` line, with no brick line right before it that repeats the rejected brick.

### B. Copy to east (after east_plan is done: RPO eval finished, check status.txt)
```bash
cd ~/Desktop/Development/26F-10423
IP=<east IP>; K="-F /dev/null -i keys/brickgpt.pem -o IdentitiesOnly=yes -o IdentityAgent=none -o UserKnownHostsFile=keys/known_hosts"
scp $K -r project/feedback_v2 ubuntu@$IP:~/brickgpt-project/
scp $K project/runs/guard_harvest/mix_small/fb2_mix.jsonl ubuntu@$IP:~/brickgpt-project/runs/guard_harvest/mix_small/
```

### C. On east (ssh in)
```bash
cd ~/brickgpt-project
cp -r src_fb src_fb2 && cp feedback_v2/src_fb2/brickrl/connectivity_guard.py src_fb2/brickrl/
diff src_fb/brickrl/connectivity_guard.py src_fb2/brickrl/connectivity_guard.py | head -60   # expect ONLY the v2 hunks (FB_BRICK/feedback_text, n_notes, _rebuild_context lines)
cp feedback_v2/scripts/arm_fb2.sh runs/guard_harvest/scripts/
tmux new -d -s fb2 'K=3 EVAL_N=42 bash runs/guard_harvest/scripts/arm_fb2.sh runs/guard_harvest/mix_small'
# watch:
tail -f runs/guard_harvest/status.txt | grep feedback2
```
If the diff shows anything other than the v2 hunks, src_fb on EC2 differs from the Mac's src. Stop and send the diff.

### D. Afterwards
The interim42 summary is in `runs/guard_harvest/status.txt` / `logs/interim_sft_feedback2_fbguard_42.log`. Paste it into the thread.

## Cost / time (estimate, not measured)
Training is about 30 to 45 min (around 2,800 examples plus replay, bs 1 × ga 16) and the merge about 3 min. The
feedback-guard eval on 42 prompts with K=3 takes about 1.5 to 2 h. That is about 2.5 h on one g5.2xlarge, roughly $3.
