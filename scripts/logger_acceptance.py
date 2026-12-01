"""Acceptance test for rollback_logger (EC2_RUNBOOK Stage 0 / SPEC 6.8) + trace consistency.
(AI-generated, 2026-11-28; see AI_USE_LOG.md)

Same seed, N captions: LoggingBrickGPT final bricks must be byte-identical to BrickGPT's, and the
logged trace must be self-consistent (attempt k+1 starts from P_k, P_k is a prefix of attempt k, ...).
Default = tiny random model on CPU with the connectivity check (no GPU/HF/WLS needed).
Real check:  uv run python scripts/logger_acceptance.py --model $M --gurobi --n 3
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import transformers  # noqa: E402
from brickgpt.models import BrickGPT, BrickGPTConfig  # noqa: E402

from brickrl.rollback_logger import LoggingBrickGPT  # noqa: E402


def check_trace(out) -> int:
    atts = out["attempts"]
    final = out["bricks"].to_txt()
    assert atts[-1]["attempt_txt"] == final, "last attempt != final"
    for a, nxt in zip(atts, atts[1:]):
        L = a["prefix_len"]
        assert L is not None and not a["stable"]
        P = "".join(ln + "\n" for ln in a["attempt_txt"].split("\n")[:L] if ln)
        assert nxt["start_len"] == L, (nxt["start_len"], L)
        assert nxt["attempt_txt"].startswith(P), "attempt k+1 does not start with P_k"
        assert a["cuts"] and (a["cuts"][-1] < 0 or a["cuts"][-1] == L), (a["cuts"], L)
        if a["brick_stress"] is not None:
            assert len(a["brick_stress"]) == a["n_bricks"]
    return sum(a.get("prefix_len") is not None for a in atts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="default: build the tiny random model from cpu_dryrun")
    ap.add_argument("--gurobi", action="store_true")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max_regenerations", type=int, default=5)
    ap.add_argument("--max_bricks", type=int, default=2000)
    args = ap.parse_args()

    eval_rows = json.load(open(ROOT / "data" / "eval_dataset.json"))
    model = args.model
    if model is None:
        from cpu_dryrun import make_tiny_model
        model = Path(tempfile.mkdtemp(prefix="logger_acc_")) / "tiny"
        make_tiny_model(model, eval_rows)
        args.max_bricks = min(args.max_bricks, 25)
    kw = dict(model_name_or_path=str(model), max_regenerations=args.max_regenerations, use_gurobi=args.gurobi,
              max_bricks=args.max_bricks)
    up, lg = BrickGPT(BrickGPTConfig(**kw)), LoggingBrickGPT(BrickGPTConfig(**kw))
    n_rb = 0
    for i, r in enumerate(eval_rows[: args.n]):
        transformers.set_seed(1000 + i)
        t0 = time.time()
        a = up(r["caption"])
        t1 = time.time()
        transformers.set_seed(1000 + i)
        s0 = lg.n_solves
        b = lg(r["caption"])
        t2 = time.time()
        same = a["bricks"].to_txt() == b["bricks"].to_txt() and a["n_regenerations"] == b["n_regenerations"]
        rb = check_trace(b)
        n_rb += rb
        print(f"  caption {i}: identical={same} bricks={len(b['bricks'])} rollbacks={rb} "
              f"solves={lg.n_solves - s0} upstream {t1 - t0:.1f}s logger {t2 - t1:.1f}s")
        assert same, "LoggingBrickGPT diverged from BrickGPT"
    print(f"PASS: {args.n} captions identical, {n_rb} rollbacks traced")
    if n_rb == 0:
        print("WARNING: no rollbacks fired; trace checks were trivial")


if __name__ == "__main__":
    main()
