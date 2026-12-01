"""Length-matched random-delete CONTROL for edit pairs (red-team §5a).
For each edit pair: chosen_ctrl = rejected continuation with the SAME number of bricks deleted, chosen at random
among bricks that are NOT in the floating set (floating bricks stay -> chosen_ctrl is still unstable).
If arm A gains only via a length / fewer-bricks shortcut, this control gains the same.
usage: python control_pairs.py --pairs pilot_pairs.jsonl --out pilot_ctrl.jsonl
"""
import argparse, json, random, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from edit_pairs import parse, fmt, grounded_set
ap = argparse.ArgumentParser(); ap.add_argument('--pairs', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()
rng = random.Random(a.seed); n_ok = n_skip = 0
with open(a.out, 'w') as f:
    for l in open(a.pairs):
        r = json.loads(l); pre = parse(r['prefix_txt']); cont = parse(r['rejected_txt']); n = len(pre)
        g = grounded_set(pre + cont)
        floating = {i for i in range(len(cont)) if (i + n) not in g}
        cand = [i for i in range(len(cont)) if i not in floating]
        k = r['n_deleted']
        if len(cand) < k: n_skip += 1; continue
        drop = set(rng.sample(cand, k))
        ch = [b for i, b in enumerate(cont) if i not in drop]
        r2 = dict(r, pair_id=r['pair_id'].replace('edit_', 'ctrl_'), pair_kind='E_ctrl', chosen_txt=fmt(ch),
                  n_w=len(ch), first_diff=min(drop))
        f.write(json.dumps(r2) + '\n'); n_ok += 1
print(f'control pairs {n_ok}, skipped {n_skip}')
