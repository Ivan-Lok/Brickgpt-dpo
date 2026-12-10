"""Run brickrl.train_dpo.main() UNCHANGED, except logging_steps=1 on the DPOConfig it builds (a log every step),
then print peak CUDA memory and s/step. (AI-generated wrapper, 2026-11-28; see AI_USE_LOG.md. Same trick as
scripts/gates/g2_step0.py; does not edit train_dpo.py.)

Usage (project root): python runs/gates_pilot/scripts/train_wrap.py <train_dpo args...>
Writes <out>/wrap_summary.json: peak memory, train_runtime, s/step, first/last logged step metrics.
"""
import json
import sys
import time

import torch

import brickrl.train_dpo as T

_DPOConfig = T.DPOConfig


def _every_step(*a, **k):
    k["logging_steps"] = 1
    return _DPOConfig(*a, **k)


KEYS = ["loss", "rewards/chosen", "rewards/rejected", "rewards/margins", "rewards/accuracies",
        "logps/chosen", "logps/rejected", "grad_norm", "learning_rate", "epoch"]

if __name__ == "__main__":
    T.DPOConfig = _every_step
    argv = sys.argv[1:]
    out = argv[argv.index("--out") + 1]
    sys.argv = ["train_dpo"] + argv
    t0 = time.time()
    T.main()
    wall = time.time() - t0
    hist = json.load(open(f"{out}/log_history.json"))
    steps = [h for h in hist if "loss" in h]
    final = next((h for h in hist if "train_runtime" in h), {})
    n_steps = steps[-1]["step"] if steps else None
    res = dict(argv=argv, n_logged_steps=len(steps), last_step=n_steps,
               train_runtime_s=final.get("train_runtime"),
               s_per_step=round(final["train_runtime"] / n_steps, 2) if final.get("train_runtime") and n_steps else None,
               wall_s_incl_load=round(wall, 1),
               peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
               peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2) if torch.cuda.is_available() else None,
               first=({k: steps[0].get(k) for k in KEYS} | {"step": steps[0]["step"]}) if steps else None,
               last=({k: steps[-1].get(k) for k in KEYS} | {"step": steps[-1]["step"]}) if steps else None)
    json.dump(res, open(f"{out}/wrap_summary.json", "w"), indent=1)
    print("WRAP_SUMMARY", json.dumps(res))
