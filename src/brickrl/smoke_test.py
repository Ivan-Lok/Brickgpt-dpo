"""Smoke test: load BrickGPT, generate 1 build in 2 settings, check Gurobi, print timing.
(AI-generated boilerplate; see AI_USE_LOG.md)

Usage: python -m brickrl.smoke_test [--model ~/brickgpt_merged]
Expect: a Gurobi license banner (WLS / Academic), then two builds with seconds and stability.
If you see 'Model too large for size-limited license', gurobi.lic is not being found.
"""
import time

import transformers
from brickgpt.models import BrickGPT, BrickGPTConfig

CAPTION = "Table featuring a flat rectangular surface over four evenly spaced legs."


def run(max_regenerations: int, model_path: str = "AvaLovelace/BrickGPT"):
    cfg = BrickGPTConfig(model_name_or_path=model_path, max_regenerations=max_regenerations, use_gurobi=True)
    model = BrickGPT(cfg)
    transformers.set_seed(42)
    t0 = time.time()
    out = model(CAPTION)
    dt = time.time() - t0
    b = out["bricks"]
    print(f"[RB={'on' if max_regenerations else 'off'}] {dt:.1f}s  bricks={len(b)}  "
          f"regens={out['n_regenerations']}  stable={b.is_stable()}  "
          f"rejections={out['rejection_reasons'].total()}  device={model.device}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="AvaLovelace/BrickGPT", help="or ~/brickgpt_merged (scripts/make_merged.py)")
    a = ap.parse_args()
    run(0, a.model)    # RS on, RB off  (= sequence sampling setting)
    run(100, a.model)  # RS on, RB on   (= full BrickGPT, where rollbacks happen)
