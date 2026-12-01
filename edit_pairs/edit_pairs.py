"""Minimal-edit floating-removal DPO pairs (plan A, notes/layercut_infill_design.md §6).
rejected = on-policy unstable continuation; chosen = same continuation with floating bricks deleted.
Chosen must be grounded (own connectivity check) and still needs Gurobi tol0 on a box (field needs_gurobi).
usage: python edit_pairs.py --samples 'ep2/sync_*/samples_*.jsonl' --pools POOL1 POOL2 --out pairs.jsonl [--max_frac .15]
"""
import argparse, glob, json, re, random, collections
PAT = re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
def parse(t): return [tuple(map(int, m)) for m in PAT.findall(t)]
def fmt(bs): return "".join(f"{h}x{w} ({x},{y},{z})\n" for h, w, x, y, z in bs)
def cells(b):
    h, w, x, y, z = b
    return {(x + i, y + j) for i in range(h) for j in range(w)}
def grounded_set(bs):
    """indices reachable from z=0 bricks via stud overlap with bricks in adjacent layers."""
    byz = collections.defaultdict(list)
    for i, b in enumerate(bs): byz[b[4]].append(i)
    C = [cells(b) for b in bs]
    seen = set(i for i in byz.get(0, [])); st = list(seen)
    while st:
        i = st.pop(); z = bs[i][4]
        for zz in (z - 1, z + 1):
            for j in byz.get(zz, []):
                if j not in seen and C[i] & C[j]: seen.add(j); st.append(j)
    return seen
def grounded(bs): return len(grounded_set(bs)) == len(bs)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', required=True); ap.add_argument('--pools', nargs='+', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--max_frac', type=float, default=.15)
    ap.add_argument('--heldout_frac', type=float, default=.2); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    P = {}
    for f in a.pools:
        for l in open(f):
            if l.strip(): r = json.loads(l); P[r['prefix_id']] = r
    S = {}
    for f in glob.glob(a.samples):
        for l in open(f):
            if l.strip(): r = json.loads(l); S[r['sample_id']] = r
    stats = collections.Counter(); out = []
    for r in S.values():
        stats['samples'] += 1
        if r['stable_strict']: stats['stable'] += 1; continue
        if not r['floating_idx']: stats['unstable_nofloat'] += 1; continue
        if not r['eos']: stats['no_eos'] += 1; continue
        p = P.get(r['prefix_id'])
        if p is None: stats['no_prefix'] += 1; continue
        pre = parse(p['prefix_txt']); cont = parse(r['continuation_txt']); n = r['prefix_len']
        assert len(pre) == n, (r['sample_id'], len(pre), n)
        if not grounded(pre): stats['prefix_not_grounded'] += 1; continue
        g = grounded_set(pre + cont)
        fl = set(i - n for i in range(n, n + len(cont)) if i not in g)  # whole ungrounded components
        if not fl: stats['float_flag_but_grounded'] += 1; continue
        if len(fl) / (n + len(cont)) > a.max_frac: stats['too_many'] += 1; continue
        ch = [b for i, b in enumerate(cont) if i not in fl]
        stats['pairs'] += 1
        out.append(dict(pair_id=f"edit_{r['sample_id']}", uid=r['uid'], variant='prefix', pair_kind='E_float',
                        caption=r['caption'], prefix_txt=p['prefix_txt'], chosen_txt=fmt(ch),
                        rejected_txt=r['continuation_txt'], chosen_eos=True, rejected_eos=True,
                        n_w=len(ch), n_l=len(cont), n_deleted=len(fl), n_flagged=len(r['floating_idx']), first_diff=min(fl),
                        prefix_len=n, sample_id=r['sample_id'], model=r['model'], needs_gurobi=True))
    uids = sorted({o['uid'] for o in out}); random.Random(a.seed).shuffle(uids)
    held = set(uids[:int(len(uids) * a.heldout_frac)])
    with open(a.out, 'w') as f:
        for o in out:
            if o['uid'] not in held: f.write(json.dumps(o) + '\n')
    with open(a.out.replace('.jsonl', '_heldout.jsonl'), 'w') as f:
        for o in out:
            if o['uid'] in held: f.write(json.dumps(o) + '\n')
    stats['train_uids'] = len(uids) - len(held); stats['heldout_uids'] = len(held)
    print(json.dumps(stats, indent=1))
if __name__ == '__main__': main()
