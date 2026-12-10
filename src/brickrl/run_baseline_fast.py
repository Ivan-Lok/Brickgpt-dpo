"""[run_baseline_fast: = run_baseline.py + --fast (fast_sampler.enable_fast, fp32); rows/meta carry sampler. Controller 2026-12-01 23:10Z.]
Baseline generation on the 250 BrickGPT eval prompts, WITHOUT the heavy BrickGPT-experiments deps.
(AI-generated boilerplate; see AI_USE_LOG.md)

Writes the SAME layout as BrickGPT-experiments/generate.py, so its evaluate.py (Elwin) reads it:
  <out>/generations/<object_id>.json   one file per prompt (resumable)
  <out>/generated_dataset.json         all rows, written at the end
Each row = eval prompt dict | {"output": bricks_txt, "rejection_reasons", "n_regenerations", "generation_time"}

Settings (paper Table 1):
  norsnorb : --max_brick_rejections 0   --max_regenerations 0
  rs       : --max_brick_rejections 500 --max_regenerations 0      (Stable@1)
  rsrb     : --max_brick_rejections 500 --max_regenerations 100    (full BrickGPT, needs Gurobi)

Usage:
  python -m brickrl.run_baseline --setting norsnorb --out runs/norsnorb_250_s42 --limit 20   # timing test
  python -m brickrl.run_baseline --setting norsnorb --out runs/norsnorb_250_s42              # all 250
  # 3 processes on one GPU (GPU is mostly idle during decoding), same --out, each does every 3rd prompt:
  for i in 0 1 2; do python -m brickrl.run_baseline --setting rs --out runs/X/rs_full250_s42 --shard $i --num_shards 3 & done

Note: the upstream experiments generate.py crashes because it reads y['lego'] but current BrickGPT
returns y['bricks'] (generate.py line ~108). That rename is the whole fix if Megha uses upstream.
"""
import argparse
import json
import os
import time
from pathlib import Path

import transformers
from brickgpt.models import BrickGPT, BrickGPTConfig

SETTINGS = {
    "norsnorb": dict(max_brick_rejections=0, max_regenerations=0),
    "rs": dict(max_brick_rejections=500, max_regenerations=0),
    "rsrb": dict(max_brick_rejections=500, max_regenerations=100),
}
DEFAULT_EVAL = Path(__file__).resolve().parents[2] / "data" / "eval_dataset.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=SETTINGS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", default=str(DEFAULT_EVAL))
    ap.add_argument("--seed", type=int, default=42)          # same default as BrickGPT-experiments
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--use_gurobi", type=int, default=1, help="only matters for rsrb")
    ap.add_argument("--model", default="AvaLovelace/BrickGPT", help="or runs/<dpo_run>/merged")
    ap.add_argument("--shard", type=int, default=0, help="run several processes into the same --out")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()

    all_prompts = json.load(open(args.eval))[: args.limit]
    prompts = [x for i, x in enumerate(all_prompts) if i % args.num_shards == args.shard]
    start = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    gen_dir = Path(args.out) / "generations"
    gen_dir.mkdir(parents=True, exist_ok=True)

    model = BrickGPT(BrickGPTConfig(model_name_or_path=args.model, use_gurobi=bool(args.use_gurobi),
                                    **SETTINGS[args.setting]))
    SAMPLER = "upstream"
    if args.fast:
        import sys as _s, hashlib as _h
        _s.path.insert(0, "fast_sampler")
        from fast_sampler import enable_fast
        enable_fast(model)
        SAMPLER = "fast_fp32 " + _h.sha256(open("fast_sampler/fast_sampler.py", "rb").read()).hexdigest()[:16]
    print(f"device={model.device} setting={args.setting} n={len(prompts)} sampler={SAMPLER}")

    rows, times = [], []
    for i, x in enumerate(prompts):
        f = gen_dir / f"{x['object_id']}.json"
        if f.exists():
            rows.append(json.load(open(f)))
            print(f"[{i + 1}/{len(prompts)}] skip (already generated)")
            continue
        transformers.set_seed(x.get("seed", args.seed))
        t0 = time.time()
        y = model(x["caption"])
        dt = time.time() - t0
        row = x | {"output": y["bricks"].to_txt(), "rejection_reasons": dict(y["rejection_reasons"]),
                   "n_regenerations": y["n_regenerations"], "generation_time": dt, "sampler": SAMPLER}
        json.dump(row, open(f, "w"))
        rows.append(row)
        times.append(dt)
        print(f"[{i + 1}/{len(prompts)}] {dt:.1f}s bricks={len(y['bricks'])} "
              f"avg={sum(times) / len(times):.1f}s/build")

    # generated_dataset.json only once EVERY prompt (all shards) is done, in eval order (Elwin's eval reads it)
    files = [gen_dir / f"{x['object_id']}.json" for x in all_prompts]
    if all(f.exists() for f in files):
        json.dump([json.load(open(f)) for f in files], open(Path(args.out) / "generated_dataset.json", "w"))
    meta = {"setting": args.setting, **SETTINGS[args.setting], "seed": args.seed, "n": len(rows),
            "model": args.model, "shard": f"{args.shard}/{args.num_shards}", "start_time": start,
            "end_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "new_builds": len(times), "seconds_total_new": sum(times), "sampler": SAMPLER}
    try:
        import torch
        meta["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else model.device
    except Exception:
        pass
    meta_name = "run_meta.json" if args.num_shards == 1 else f"run_meta_shard{args.shard}.json"
    json.dump(meta, open(Path(args.out) / meta_name, "w"), indent=2)
    print("done:", meta)


if __name__ == "__main__":
    main()
