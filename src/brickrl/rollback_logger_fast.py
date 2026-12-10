"""Rollback logging for prefix pairs.  [rollback_logger_fast: identical to rollback_logger.py (sha 17c7d256) + --fast flag
(enable_fast from fast_sampler/fast_sampler.py, fp32, exact-replay sampler); row adds "sampler". Controller 2026-12-01 22:10Z.]
(AI-generated, 2026-11-28, for rapid experiments; Ivan/Megha to review + refine. See AI_USE_LOG.md)

LoggingBrickGPT = BrickGPT with the same __call__ loop, plus a full trace of every attempt:

  attempt k:  bricks_k = start_k ⊕ new_k          (start_k = prefix fed to the LLM)
  if unstable: P_k = cut(bricks_k)                 (upstream cut loops until stable, so P_k can be
                                                    shorter than "before the first flagged brick",
                                                    and can even cut INTO start_k)
  y_l(k) = bricks_k[len(P_k):]    y_w(k) = final[len(P_k):]  iff final stable and final[:len(P_k)] == P_k
  (the y_w check lives in build_pairs.py; here we only log)

What is logged per attempt (enough to recompute everything offline; NO extra Gurobi solves on the
GPU box: _stability_scores is cached by to_txt(), and upstream already solves each structure twice):
  attempt_txt, start_len, n_new, stable, floating idx, per-brick max stress (len = n bricks),
  first_flagged_idx (first brick with stress >= 1 in the ORIGINAL attempt), cut trace (index of each
  cut-loop iteration), prefix_len (= len(P_k)), seconds.
The per-brick stress + cut trace is what Gate 1 (credit assignment, notes/dpo_validation_plan.md R1)
needs: it shows whether the cut point is where the stress actually is.

--stability_tol (default 0 = upstream): upstream flags a brick when ANY equilibrium residual is > 0
strictly, and float noise (1e-22..1e-14 N) then flags every brick -> P = empty (EC2 gate 2026-11-28).
With tol > 0 the logger's own stable/cut decisions use residual > tol (brickrl/stability_tol.py; same
single solve). Each attempt ALSO logs brick_stress_strict / first_flagged_idx_strict / stable_strict
(tol 0 = what eval uses) and raw brick_residual + brick_minc_ratio, so any tol can be recomputed
offline. final_stable is at the logger's tol; final_stable_strict is what eval would say.

Determinism: the cache does not touch torch RNG, so with the same seed LoggingBrickGPT gives the
byte-identical final build as BrickGPT (scripts/logger_acceptance.py checks this).

Usage:
  python -m brickrl.rollback_logger --model $M --captions data/captions_pilot.jsonl \
      --out data/rollbacks_pilot.jsonl --shard 0 --num_shards 3 [--max_regenerations 20]
Resumable (skips uids already in --out). Duplicate uids in --captions are skipped (first wins).
Dynamic queue (no idle workers; captions take 35 s to 35 min):
  for i in 0 1 2; do python -m brickrl.rollback_logger --model $M --captions data/captions_1100.jsonl \
      --queue_dir data/queue_main --worker w$i --out data/rollbacks_main_w$i.jsonl --longest_first \
      --stability_tol 1e-6 --skip_uids_from data/rollbacks_pilot*.jsonl data/rollbacks_main_w*.jsonl & done
  A restarted worker (same --worker) releases its own unfinished claims. Per-attempt progress -> stderr.
"""
import argparse
import logging
import os
import socket
import sys
import time
import zlib
from collections import Counter

import numpy as np
import transformers
from brickgpt.data import BrickStructure
from brickgpt.models import BrickGPT, BrickGPTConfig

from .io_utils import append_jsonl, done_keys, read_jsonl
from .stability_tol import per_brick_raw, raw_solve, scores_at_tol

logger = logging.getLogger(__name__)


def per_brick_stress(bricks: BrickStructure, scores: np.ndarray | None) -> list[float] | None:
    if scores is None:
        return None
    return [round(float(np.max(scores[b.slice])), 4) for b in bricks.bricks]


class LoggingBrickGPT(BrickGPT):
    def __init__(self, cfg: BrickGPTConfig, stability_tol: float = 0.0):
        """stability_tol: residual tolerance for the logger's OWN stable/cut decisions (Gurobi only).
        0 = upstream behaviour (residual > 0 strictly => score 1). Eval is never affected."""
        super().__init__(cfg)
        self.stability_tol = stability_tol
        self._score_cache: dict[str, np.ndarray] = {}
        self._raw_cache: dict[str, dict] = {}
        self.n_solves = 0
        self.progress = False   # per-attempt line to stderr

    def _raw(self, bricks: BrickStructure) -> dict:
        key = bricks.to_txt()
        if key not in self._raw_cache:
            self.n_solves += 1
            self._raw_cache[key] = raw_solve(bricks)
        return self._raw_cache[key]

    # ---- cached stability (same semantics as upstream is_stable / is_connected) ----
    def _stability_scores(self, bricks: BrickStructure, tol: float | None = None) -> np.ndarray:
        if not self.use_gurobi:
            key = bricks.to_txt()
            if key not in self._score_cache:
                self.n_solves += 1
                self._score_cache[key] = super()._stability_scores(bricks)
            return self._score_cache[key]
        return scores_at_tol(bricks, self._raw(bricks), self.stability_tol if tol is None else tol)

    def _is_stable(self, bricks: BrickStructure) -> bool:
        # upstream: is_stable() / is_connected() = not floating, no collisions, max score < 1
        if bricks.has_floating_bricks() or bricks.has_collisions():
            return False
        return bool(self._stability_scores(bricks).max() < 1)

    def _cut_with_trace(self, bricks: BrickStructure) -> tuple[BrickStructure, list[int]]:
        """= upstream _remove_all_bricks_after_first_unstable_brick, but returns the cut index of each loop."""
        cuts = []
        while True:
            if self._is_stable(bricks):
                return bricks, cuts
            scores = self._stability_scores(bricks)
            idx = next((i for i, b in enumerate(bricks.bricks) if np.any(scores[b.slice] >= 1)), -1)
            cuts.append(idx)
            bricks = BrickStructure(bricks.bricks[:idx])

    def _attempt_record(self, k, bricks, start_len, seconds):
        floating = [i for i, b in enumerate(bricks.bricks) if bricks.brick_floats(b)]
        rec = dict(attempt=k, start_len=start_len, n_bricks=len(bricks), n_new=len(bricks) - start_len,
                   attempt_txt=bricks.to_txt(), floating_idx=floating, seconds=round(seconds, 2))
        if len(bricks) and not bricks.has_collisions():
            scores = self._stability_scores(bricks)
            stress = per_brick_stress(bricks, scores)
            rec["brick_stress"] = stress          # at self.stability_tol (what the cut used)
            rec["max_stress"] = max(stress) if stress else None
            rec["first_flagged_idx"] = next((i for i, s in enumerate(stress) if s >= 1), None)
            if self.use_gurobi:   # strict (tol 0 = upstream/eval) scores + raw residuals, same solve
                strict = per_brick_stress(bricks, self._stability_scores(bricks, tol=0.0))
                rec["brick_stress_strict"] = strict
                rec["first_flagged_idx_strict"] = next((i for i, s in enumerate(strict) if s >= 1), None)
                rec["stable_strict"] = (not bricks.has_floating_bricks()) and max(strict) < 1
                res, mc = per_brick_raw(bricks, self._raw(bricks))
                rec["brick_residual"] = None if res is None else [None if r is None else float(f"{r:.3g}") for r in res]
                rec["brick_minc_ratio"] = None if mc is None else [None if m is None else round(m, 4) for m in mc]
                rec["solve_ok"] = bool(self._raw(bricks)["ok"])
        else:
            rec["brick_stress"] = rec["max_stress"] = rec["first_flagged_idx"] = None
        return rec

    def __call__(self, caption: str) -> dict:
        bricks = None
        starting_bricks = BrickStructure([])
        rejection_reasons = Counter()
        regeneration_num = None
        attempts = []
        self._score_cache.clear()
        self._raw_cache.clear()

        for regeneration_num in range(self.max_regenerations + 1):
            t0 = time.time()
            start_len = len(starting_bricks)
            bricks, this_rejection_reasons = self._generate_structure(caption, starting_bricks=starting_bricks)
            rejection_reasons.update(this_rejection_reasons)
            stable = self.max_regenerations == 0 or self._is_stable(bricks)
            rec = self._attempt_record(regeneration_num, bricks, start_len, time.time() - t0)
            rec["stable"] = bool(self._is_stable(bricks)) if self.max_regenerations == 0 else bool(stable)
            attempts.append(rec)
            if self.progress:
                print(f"    attempt {regeneration_num}: start {start_len} -> {len(bricks)} bricks, "
                      f"stable={rec['stable']} {rec['seconds']:.0f}s", file=sys.stderr, flush=True)
            if stable:
                break
            if regeneration_num == self.max_regenerations:
                logger.warning(f'Failed to generate a stable structure after {regeneration_num + 1} attempts.\n')
                rec["prefix_len"] = None   # no rollback after the last attempt
                break
            starting_bricks, cuts = self._cut_with_trace(bricks)
            rec["cuts"] = cuts
            rec["prefix_len"] = len(starting_bricks)

        return {
            'bricks': bricks,
            'rejection_reasons': rejection_reasons,
            'n_regenerations': regeneration_num,
            'attempts': attempts,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="AvaLovelace/BrickGPT", help="or ~/brickgpt_merged")
    ap.add_argument("--max_regenerations", type=int, default=20,
                    help="upstream default 100; 20 caps the long time tail (research decision, see AI_USE_LOG)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="first N captions (tiny tests)")
    ap.add_argument("--skip_uids_from", nargs="*", default=[], help="jsonl files whose uids to skip (e.g. pilot)")
    ap.add_argument("--no_gurobi", action="store_true", help="connectivity check instead (CPU tests only)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--stability_tol", type=float, default=0.0,
                    help="residual tolerance (N) for the logger's stable/cut decisions; 0 = upstream. "
                         "EC2 2026-11-28: residuals 1e-22..1e-14 are float noise -> we use 1e-6")
    ap.add_argument("--max_bricks", type=int, default=2000)
    ap.add_argument("--queue_dir", default=None,
                    help="dynamic work queue: each worker claims a uid via an O_EXCL file here (overrides "
                         "--shard). Give each worker its own --out and --worker name.")
    ap.add_argument("--worker", default=None, help="worker name for --queue_dir (default host-pid); reuse the "
                    "same name on restart so its unfinished claims are released")
    ap.add_argument("--longest_first", action="store_true",
                    help="LPT order: captions with the most GT bricks first (cuts the tail)")
    ap.add_argument("--quiet", action="store_true", help="no per-attempt progress lines on stderr")
    ap.add_argument("--fast", action="store_true", help="enable_fast (fast_sampler, fp32, same RNG stream)")
    args = ap.parse_args()

    cfg = BrickGPTConfig(model_name_or_path=args.model, max_regenerations=args.max_regenerations,
                         use_gurobi=not args.no_gurobi, device=args.device, max_bricks=args.max_bricks)
    model = LoggingBrickGPT(cfg, stability_tol=args.stability_tol)
    model.progress = not args.quiet
    if args.fast:
        sys.path.insert(0, "fast_sampler")
        from fast_sampler import enable_fast
        enable_fast(model)

    skip = done_keys(args.out, "uid")
    for f in args.skip_uids_from:
        skip |= done_keys(f, "uid")
    seen, caps = set(), []
    for c in read_jsonl(args.captions):          # dedupe uids (captions_1100 has 2 dups)
        if c["uid"] in seen:
            continue
        seen.add(c["uid"])
        caps.append(c)
    caps = caps[: args.limit]
    if args.longest_first:
        caps.sort(key=lambda c: -len([ln for ln in (c.get("gt_bricks") or "").split("\n") if ln.strip()]))
    if args.queue_dir:
        qd, worker = args.queue_dir, args.worker or f"{socket.gethostname()}-{os.getpid()}"
        os.makedirs(qd, exist_ok=True)
        for fn in os.listdir(qd):   # release my own stale claims (crash/kill) that never reached --out
            if fn.endswith(".claim") and fn[:-6] not in skip:
                try:
                    with open(os.path.join(qd, fn)) as f:
                        owner = f.read().split("\t")[0]
                    if owner == worker:
                        os.remove(os.path.join(qd, fn))
                except OSError:
                    pass
        caps = [c for c in caps if c["uid"] not in skip]
        print(f"queue mode: worker {worker}, {len(caps)} candidate captions", flush=True)
    else:
        caps = [c for i, c in enumerate(caps) if i % args.num_shards == args.shard and c["uid"] not in skip]
        print(f"{len(caps)} captions to run (shard {args.shard}/{args.num_shards})", flush=True)

    def claim(uid) -> bool:
        if not args.queue_dir:
            return True
        try:
            fd = os.open(os.path.join(args.queue_dir, f"{uid}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, f"{worker}\t{time.time():.0f}\n".encode())
        os.close(fd)
        return True

    n_stable = n_rb = n_done = 0
    for j, c in enumerate(caps):
        if not claim(c["uid"]):
            continue
        n_done += 1
        transformers.set_seed(args.seed * 100003 + zlib.crc32(str(c["uid"]).encode()) % 100003)
        t0, s0 = time.time(), model.n_solves
        out = model(c["caption"])
        b = out["bricks"]
        final_stable = out["attempts"][-1]["stable"]
        n_rollbacks = sum(a.get("prefix_len") is not None for a in out["attempts"])
        append_jsonl(args.out, {
            "uid": c["uid"], "category": c.get("category"), "train_idx": c.get("train_idx"),
            "caption": c["caption"], "gt_bricks": c.get("gt_bricks"),
            "final_txt": b.to_txt(), "n_bricks": len(b), "final_stable": final_stable,
            "n_regenerations": out["n_regenerations"], "n_rollbacks": n_rollbacks,
            "attempts": out["attempts"], "rejections": dict(out["rejection_reasons"]),
            "seconds": round(time.time() - t0, 2), "n_solves": model.n_solves - s0,
            "model": args.model, "seed": args.seed, "max_regenerations": args.max_regenerations,
            "use_gurobi": not args.no_gurobi, "stability_tol": args.stability_tol,
            "final_stable_strict": out["attempts"][-1].get("stable_strict"), "sampler": "fast_fp32" if args.fast else "upstream",
        })
        n_stable += final_stable
        n_rb += n_rollbacks
        print(f"[{j + 1}/{len(caps)}, mine {n_done}] uid={c['uid']} bricks={len(b)} rollbacks={n_rollbacks} "
              f"stable={final_stable} {time.time() - t0:.0f}s", flush=True)
    if n_done:
        print(f"done: stable {n_stable}/{n_done}, rollbacks/caption {n_rb / n_done:.2f}")


if __name__ == "__main__":
    main()
