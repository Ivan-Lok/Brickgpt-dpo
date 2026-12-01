"""harvest2: breadth harvest sampler = bon_sample.py + HARVEST-ONLY runaway early stop (AI-generated, Claude, 2026-12-01).
Changes vs bon_sample.py: --cap_mult default 1.5; --height_over H stops a sample once build height > gt_height + H
(logged as stop_reason="height", eos=False); stop_reason "cap" when max_bricks hit. NEVER use for eval (eval cap unchanged).

Original docstring: Best-of-N on-policy sampler from rollback prefixes (AI-generated, Claude, 2026-11-30; see AI_USE_LOG.md).

For every prefix in --pool (training captions only), sample N continuations with --model under the SAME inference
setting as eval (run_baseline "rs": rejection sampling on, rollback off, temp 0.6, logit masking), then label each
full build (prefix + continuation) with Gurobi stability at tol 0 (= eval) and tol 1e-6, per-brick stress, floating idx.

Harvest-once logging:
  --out      one row per sample (sample_id, prefix_id, j, seed, continuation, full build, labels, timings, max_bricks cap)
  --events   event log v2 from connectivity_guard (every sampled candidate brick incl. rejected + reason, token logprob
             sums lp_s/lp_m, temperature, EOS, accepted). guard_mode "reject" with guard_max_rejections=0 never
             rejects a brick for the guard, so sampling == upstream BrickGPT (only adds a "would kill" flag gave_up).
  run meta   model sha256, code sha256, argv, versions -> <out>.meta_<worker>.json

Queue: prefixes are claimed with O_EXCL files in --queue_dir (one worker owns all N samples of a prefix); resumable
(sample_ids already in --out are skipped). --share i/M splits the pool across machines.
Runaway cap: max_bricks = min(2000, prefix_len + cap_mult * gt_n + 20). A sample that hits the cap has eos=False and
counts as runaway (never chosen). Logged per sample.
"""
import argparse
import json
import os
import socket
import time
import zlib
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--queue_dir", required=True)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--share", default=None, help="i/M")
    ap.add_argument("--max_order", type=int, default=None, help="only prefixes with order < this")
    ap.add_argument("--min_order", type=int, default=None, help="only prefixes with order >= this")
    ap.add_argument("--cap_mult", type=float, default=1.5)
    ap.add_argument("--fast", action="store_true", help="fast_sampler (exact-match drop-in, 2x/worker; fp32)")
    ap.add_argument("--height_over", type=int, default=3, help="stop when height > gt_height + this (harvest only)")
    ap.add_argument("--stability_tol", type=float, default=1e-6)
    args = ap.parse_args()

    import transformers
    from brickgpt.data import BrickStructure
    from brickgpt.models import BrickGPTConfig

    from brickrl.connectivity_guard import make_guarded_class
    from brickrl.guard_harvest import static_info
    from brickrl.rollback_logger import LoggingBrickGPT
    from brickrl.run_baseline import SETTINGS

    pool = [json.loads(l) for l in open(args.pool)]
    pool.sort(key=lambda p: p["order"])
    if args.max_order is not None:
        pool = [p for p in pool if p["order"] < args.max_order]
    if args.min_order is not None:
        pool = [p for p in pool if p["order"] >= args.min_order]
    if args.share:
        i, m = map(int, args.share.split("/"))
        pool = [p for k, p in enumerate(pool) if k % m == i]

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try:
                done.add(json.loads(l)["sample_id"])
            except Exception:  # noqa: BLE001  (partial last line)
                pass
    qd = Path(args.queue_dir)
    qd.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    for c in qd.glob("*.claim"):  # release my own stale claims
        try:
            info = json.loads(c.read_text())
        except Exception:  # noqa: BLE001
            continue
        if info.get("worker") == args.worker and info.get("host") == host:
            c.unlink(missing_ok=True)

    def claim(pid):
        try:
            fd = os.open(qd / f"{pid}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, json.dumps(dict(worker=args.worker, pid=os.getpid(), host=host, t=time.time())).encode())
        os.close(fd)
        return True

    G = make_guarded_class(base=LoggingBrickGPT)
    cfg = BrickGPTConfig(model_name_or_path=args.model, use_gurobi=True, **SETTINGS["rs"])
    model = G(cfg, stability_tol=args.stability_tol, guard_mode="reject", guard_max_rejections=0)
    if args.fast:
        import sys, hashlib
        sys.path.insert(0, "fast_sampler")
        from fast_sampler import enable_fast
        enable_fast(model)
        args.fast_sha = hashlib.sha256(open("fast_sampler/fast_sampler.py", "rb").read()).hexdigest()
        args.sampler = "fast_fp32"
    static = static_info(argparse.Namespace(model=args.model)) | dict(bon_args=vars(args))
    model.enable_event_log(args.events, static=static)
    from collections import Counter
    _orig = model.generate_brick_with_rejection_sampling
    model._h2_limit = None
    model._h2_stopped = None

    def _gen(prompt=None, bricks=None):
        lim = model._h2_limit
        if lim is not None and bricks is not None and len(bricks):
            h = max(b.z for b in bricks.bricks) + 1
            if h > lim:
                model._h2_stopped = "height"
                model._log("early_stop", reason="height", height=h, limit=lim, n_bricks=len(bricks))
                return "", Counter()
        return _orig(prompt, bricks=bricks)
    model.generate_brick_with_rejection_sampling = _gen
    json.dump(dict(static=static, start=time.strftime("%FT%T%z")),
              open(f"{args.out}.meta_{args.worker}.json", "w"), indent=1)
    print(f"[{args.worker}] pool {len(pool)} prefixes, n={args.n}, done {len(done)}", flush=True)

    fo = open(args.out, "a", buffering=1)
    n_new = 0
    for p in pool:
        sids = [f"{p['prefix_id']}_{j}" for j in range(args.n)]
        if all(s in done for s in sids) or not claim(p["prefix_id"]):
            continue
        start = BrickStructure.from_txt(p["prefix_txt"]) if p["prefix_txt"].strip() else BrickStructure([])
        cap = int(min(2000, p["prefix_len"] + args.cap_mult * p["gt_n"] + 20))
        for j, sid in enumerate(sids):
            if sid in done:
                continue
            seed = args.seed * 100003 + zlib.crc32(sid.encode()) % 100003
            transformers.set_seed(seed)
            model.max_bricks = cap
            model._h2_limit = (p["gt_height"] + args.height_over) if args.height_over is not None and p.get("gt_height") else None
            model._h2_stopped = None
            model.guard_stats.clear()
            model._score_cache.clear()
            model._raw_cache.clear()
            model._ev_call += 1
            model._ev_attempt = -1
            model._ev_caption_id = sid
            model._log("sample_begin", caption=p["caption"], meta=dict(uid=p["uid"], prefix_id=p["prefix_id"], j=j,
                       seed=seed, worker=args.worker, max_bricks=cap, prefix_len=p["prefix_len"]),
                       config=model._ev_config())
            t0 = time.time()
            bricks, rr = model._generate_structure(p["caption"], starting_bricks=start)
            dt = time.time() - t0
            rec = model._attempt_record(0, bricks, len(start), dt)
            stable_tol = bool(model._is_stable(bricks)) if len(bricks) else False
            full = bricks.to_txt()
            cont = "".join(l + "\n" for l in full.splitlines()[len(start):])
            row = dict(sample_id=sid, prefix_id=p["prefix_id"], uid=p["uid"], j=j, seed=seed, worker=args.worker,
                       model=args.model, caption=p["caption"], prefix_len=p["prefix_len"], n_new=len(bricks) - len(start),
                       n_bricks=len(bricks), max_bricks=cap, eos=(len(bricks) < cap and model._h2_stopped is None),
                       stop_reason=model._h2_stopped or ("cap" if len(bricks) >= cap else "eos"),
                       height_limit=model._h2_limit, gt_n=p.get("gt_n"), gt_height=p.get("gt_height"), continuation_txt=cont,
                       stable_strict=rec.get("stable_strict"), stable_tol=stable_tol, stability_tol=args.stability_tol,
                       floating_idx=rec.get("floating_idx"), max_stress=rec.get("max_stress"),
                       first_flagged_idx_strict=rec.get("first_flagged_idx_strict"),
                       brick_stress_strict=rec.get("brick_stress_strict"), brick_residual=rec.get("brick_residual"),
                       rejection_reasons=dict(rr), seconds=round(dt, 2), t=time.time())
            model._log("sample_end", output=full, n_bricks=len(bricks), eos=row["eos"],
                       stable_strict=row["stable_strict"], dt=round(dt, 3))
            fo.write(json.dumps(row) + "\n")
            n_new += 1
            print(f"[{args.worker}] {sid} order={p['order']} +{row['n_new']} bricks eos={row['eos']} "
                  f"stable0={row['stable_strict']} {dt:.0f}s", flush=True)
    print(f"[{args.worker}] done, {n_new} new samples", flush=True)


if __name__ == "__main__":
    main()
