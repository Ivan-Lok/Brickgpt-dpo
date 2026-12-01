"""SYNTHETIC pairs for the DPO pipeline check ONLY (not real rollback pairs, not a result).
(AI-generated boilerplate; see AI_USE_LOG.md)

chosen  = a real (stable) StableText2Brick training build, or its suffix after a prefix P
rejected = the same bricks lifted up by `lift` layers (floating = obviously unstable)
Writes the three formats train_dpo.py reads: seq, prefix, local_m{m}.

Usage: python -m brickrl.make_synthetic_pairs --n 64 --out_dir data/synthetic
"""
import argparse
import random

from datasets import load_dataset

from .io_utils import write_jsonl


def lift(lines, dz, world=20):
    out = []
    for ln in lines:
        dims, pos = ln.split(" ")
        x, y, z = pos.strip("()").split(",")
        out.append(f"{dims} ({x},{y},{min(int(z) + dz, world - 1)})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out_dir", default="data/synthetic")
    ap.add_argument("--max_bricks", type=int, default=60, help="keep sequences short for a T4")
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--lift", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    ds = load_dataset("AvaLovelace/StableText2Brick", split="train")
    seq, pre, loc = [], [], []
    for i in rng.sample(range(len(ds)), len(ds)):
        r = ds[i]
        lines = [l for l in r["bricks"].strip().split("\n") if l]
        if not (12 <= len(lines) <= args.max_bricks):
            continue
        cap = rng.choice(r["captions"])
        k = rng.randint(len(lines) // 3, 2 * len(lines) // 3)       # fake "rollback point"
        P, yw = lines[:k], lines[k:]
        yl = lift(yw, args.lift)
        base = dict(uid=str(i), caption=cap, n_w=len(yw), n_l=len(yl), iou_w=None, iou_l=None)
        seq.append(base | dict(pair_id=f"seq_{i}", variant="seq", prefix_txt="",
                               chosen_txt="\n".join(lines) + "\n", rejected_txt="\n".join(P + yl) + "\n",
                               chosen_eos=True, rejected_eos=True))
        pre.append(base | dict(pair_id=f"prefix_{i}", variant="prefix", prefix_txt="\n".join(P) + "\n",
                               chosen_txt="\n".join(yw) + "\n", rejected_txt="\n".join(yl) + "\n",
                               chosen_eos=True, rejected_eos=True))
        m = min(args.m, len(yw), len(yl))
        loc.append(base | dict(pair_id=f"local_{i}", variant=f"local_m{args.m}", prefix_txt="\n".join(P) + "\n",
                               chosen_txt="\n".join(yw[:m]) + "\n", rejected_txt="\n".join(yl[:m]) + "\n",
                               chosen_eos=False, rejected_eos=False, n_w=m, n_l=m))
        if len(seq) >= args.n:
            break
    for name, rows in [("seq", seq), ("prefix", pre), (f"local_m{args.m}", loc)]:
        write_jsonl(f"{args.out_dir}/pairs_{name}.jsonl", rows)
        print(f"{name}: {len(rows)} synthetic pairs -> {args.out_dir}/pairs_{name}.jsonl")


if __name__ == "__main__":
    main()
