"""Run run_baseline (eval) or rollback_logger (harvest) with the connectivity guard, without editing them.
(AI-generated, 2026-11-28; see AI_USE_LOG.md and connectivity_guard.py)

  python -m brickrl.run_guarded eval    --guard_mode reject [--guard_max_rejections 20] <run_baseline args>
  python -m brickrl.run_guarded harvest --guard_mode reject <rollback_logger args>

eval    : swaps run_baseline's BrickGPT for GuardedBrickGPT (e.g. "SFT + guard" baseline, RS on / RB off:
          --setting rs). Output layout unchanged; guard counts land in rejection_reasons as stats_guard_*.
harvest : swaps rollback_logger's LoggingBrickGPT for a guarded subclass, so floating bricks are blocked
          during generation and the Gurobi rollbacks that remain are (mostly) load-bearing physics -> physics
          pairs for R2. Note: in rollback mode the guard's own cuts are NOT logged as attempts.
"""
import argparse
import sys

from .connectivity_guard import make_guarded_class


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("target", choices=["eval", "harvest"])
    ap.add_argument("--guard_mode", choices=["reject", "rollback", "off"], default="reject")
    ap.add_argument("--guard_max_rejections", type=int, default=20)
    ap.add_argument("--guard_max_rollbacks", type=int, default=20)
    g, rest = ap.parse_known_args()
    kw = dict(guard_mode=g.guard_mode, guard_max_rejections=g.guard_max_rejections,
              guard_max_rollbacks=g.guard_max_rollbacks)
    sys.argv = [f"brickrl.run_guarded {g.target}"] + rest
    print(f"[run_guarded] {g.target} with guard {kw}", file=sys.stderr, flush=True)
    if g.target == "eval":
        from . import run_baseline as mod
        G = make_guarded_class()
        mod.BrickGPT = lambda cfg: G(cfg, **kw)
    else:
        from . import rollback_logger as mod
        G = make_guarded_class(mod.LoggingBrickGPT)
        mod.LoggingBrickGPT = lambda cfg, **k: G(cfg, **k, **kw)
    mod.main()


if __name__ == "__main__":
    main()
