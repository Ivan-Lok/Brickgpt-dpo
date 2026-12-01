"""Sequence sampling for RFT / DPO-seq: K builds per caption, rejection sampling ON, rollback OFF,
each labelled with the exact Gurobi stability S(B) = 1[min_i s_i > 0].
(AI-generated boilerplate; see AI_USE_LOG.md)

Usage: python -m brickrl.sample_sequences --captions data/captions_100.jsonl --k 4 \
           --out data/seq_samples.jsonl
Resumable: rows already in --out are skipped.
"""
import argparse
import time
import zlib

import numpy as np
import transformers
from tqdm import tqdm
from brickgpt.models import BrickGPT, BrickGPTConfig

from .io_utils import read_jsonl, append_jsonl, done_keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--out", default="data/seq_samples.jsonl")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0, help="for running on several GPUs/instances")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--model", default="AvaLovelace/BrickGPT", help="or runs/<run>/merged (e.g. RFT round 2)")
    args = ap.parse_args()

    model = BrickGPT(BrickGPTConfig(model_name_or_path=args.model, max_regenerations=0, use_gurobi=True))  # RS on (default 500), RB off
    done = done_keys(args.out, "sample_id")
    caps = [c for i, c in enumerate(read_jsonl(args.captions)) if i % args.num_shards == args.shard]

    n_stable = n_total = 0
    for c in tqdm(caps):
        for j in range(args.k):
            sid = f"{c['uid']}_{j}"
            if sid in done:
                continue
            transformers.set_seed(args.seed * 100003 + zlib.crc32(sid.encode()) % 100003)
            t0 = time.time()
            out = model(c["caption"])
            b = out["bricks"]
            # ONE Gurobi solve per build (b.is_stable() would solve the same model a second time)
            scores = b.stability_scores() if len(b) else None   # per-voxel stress; brick fails at >= 1
            stable = bool(np.max(scores) < 1) if len(b) else False
            append_jsonl(args.out, {
                "sample_id": sid, "uid": c["uid"], "category": c["category"], "caption": c["caption"],
                "bricks": b.to_txt(), "n_bricks": len(b), "stable": stable,
                "max_stress": float(np.max(scores)) if len(b) else None,
                "seconds": round(time.time() - t0, 2),
                "rejections": dict(out["rejection_reasons"]),
            })
            n_total += 1
            n_stable += stable
    if n_total:
        print(f"Stable@1 on this run: {n_stable}/{n_total} = {n_stable / n_total:.3f}")


if __name__ == "__main__":
    main()
