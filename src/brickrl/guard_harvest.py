"""Guard harvest runner (AI-generated, 2026-11-29; see AI_USE_LOG.md): GuardedBrickGPT + event log v2 over a shared
work queue.

The per-prompt logic is the same as run_baseline:
  - transformers.set_seed(x.get("seed", seed)), then model(caption), with run_baseline's SETTINGS[setting] config;
  - the same row is written to <out>/generations/<object_id>.json (atomically).
So a prompt's output does not depend on which worker ran it, or in what order.

Queue (one machine): workers share --queue_dir. A worker claims a prompt by creating <queue_dir>/<object_id>.claim
with O_EXCL; the file holds worker, pid, host and time.
  - On start, a worker releases its own stale claims (same --worker name, no output yet).
  - When its pass is over, it takes over claims of workers that are no longer alive (same host, pid gone).
Order and stages:
  - --order shortest_first sorts by gt_bricks (stable).
  - --max_gt / --min_gt restrict the run to a GT-size stage (small half: --max_gt 119).
  - --share i/M takes every M-th prompt of the ordered list (for splitting across machines).
Event log: --log_events path ("{worker}" is replaced). Run-level static info (model snapshot hashes, sha256 of
src/brickrl/*.py, the brickgpt commit, library versions, host, GPU, argv) goes into every caption_begin.

Usage: python -m brickrl.guard_harvest --prompts runs/guard_harvest_prep/train_tc397.json \
         --out runs/guard_harvest/sft_guard --queue_dir runs/guard_harvest/queue --worker w0 \
         --log_events runs/guard_harvest/raw/events_{worker}.jsonl --model AvaLovelace/BrickGPT --setting rs --seed 42 \
         --guard_mode reject --guard_max_rejections 20 --order shortest_first --max_gt 119
"""
import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_info(name: str) -> dict:
    """Identify the weights without network access: snapshot commit hashes for HF repos (adapter + its base),
    sha256 of the files for a local dir."""
    p = Path(name)
    if p.exists():
        return dict(kind="local", path=str(p.resolve()),
                    files={f.name: sha256_file(f) for f in sorted(p.iterdir())
                           if f.suffix in (".safetensors", ".json", ".bin") and f.is_file()})
    out = dict(kind="hf", repo=name)
    try:
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(name, local_files_only=True))
        out["snapshot"] = snap.name
        cfg = snap / "adapter_config.json"
        if cfg.exists():
            base = json.load(open(cfg)).get("base_model_name_or_path")
            out["adapter_config_sha256"] = sha256_file(cfg)
            out["base"] = dict(repo=base, snapshot=Path(snapshot_download(base, local_files_only=True)).name)
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return out


def static_info(args) -> dict:
    import importlib.metadata as md

    import torch
    import transformers
    src = ROOT / "src" / "brickrl"
    info = dict(code_sha256={f.name: sha256_file(f) for f in sorted(src.glob("*.py"))},
                versions=dict(python=platform.python_version(), torch=torch.__version__,
                              transformers=transformers.__version__),
                host=socket.gethostname(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                argv=sys.argv, model=model_info(args.model))
    try:
        d = md.distribution("brickgpt")
        direct = json.loads(d.read_text("direct_url.json") or "{}")
        info["brickgpt"] = dict(version=d.version, commit=direct.get("vcs_info", {}).get("commit_id"))
    except Exception as e:  # noqa: BLE001
        info["brickgpt"] = dict(error=repr(e))
    try:
        info["peft"] = md.version("peft")
    except Exception:  # noqa: BLE001
        pass
    return info


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def gt_size(x) -> int:
    """GT brick count. In the caption files `gt_bricks` is the GT build TEXT (one brick per line), elsewhere a count."""
    g = x.get("gt_n_bricks", x.get("gt_bricks"))
    if isinstance(g, str):
        return sum(1 for ln in g.splitlines() if ln.strip())
    return int(g or 0)


def select_prompts(prompts, order="file", max_gt=None, min_gt=None, share=None):
    xs = list(prompts)
    if order == "shortest_first":
        xs = sorted(xs, key=gt_size)                                     # sorted() is stable
    if max_gt is not None:
        xs = [x for x in xs if gt_size(x) <= max_gt]
    if min_gt is not None:
        xs = [x for x in xs if gt_size(x) >= min_gt]
    if share:
        i, m = map(int, share.split("/"))
        xs = [x for k, x in enumerate(xs) if k % m == i]
    return xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="eval-format json list (object_id, caption, [gt_bricks], ...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--queue_dir", required=True)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--log_events", default=None, help="JSONL path; '{worker}' is replaced")
    ap.add_argument("--model", default="AvaLovelace/BrickGPT")
    ap.add_argument("--setting", default="rs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use_gurobi", type=int, default=1)
    ap.add_argument("--guard_mode", choices=["reject", "rollback", "off", "feedback"], default="reject")
    ap.add_argument("--guard_max_rejections", type=int, default=20)
    ap.add_argument("--guard_max_rollbacks", type=int, default=20)
    ap.add_argument("--order", choices=["file", "shortest_first"], default="file")
    ap.add_argument("--max_gt", type=int, default=None)
    ap.add_argument("--min_gt", type=int, default=None)
    ap.add_argument("--share", default=None, help="i/M: take every M-th prompt (split across machines)")
    args = ap.parse_args()

    import transformers
    from brickgpt.models import BrickGPTConfig

    from .connectivity_guard import make_guarded_class
    from .run_baseline import SETTINGS

    prompts = select_prompts(json.load(open(args.prompts)), args.order, args.max_gt, args.min_gt, args.share)
    gen_dir = Path(args.out) / "generations"
    gen_dir.mkdir(parents=True, exist_ok=True)
    qd = Path(args.queue_dir)
    qd.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    for c in qd.glob("*.claim"):                                         # release my own stale claims
        try:
            info = json.loads(c.read_text())
        except Exception:  # noqa: BLE001
            continue
        if info.get("worker") == args.worker and info.get("host") == host and not (gen_dir / f"{c.stem}.json").exists():
            c.unlink(missing_ok=True)

    def claim(oid) -> bool:
        try:
            fd = os.open(qd / f"{oid}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, json.dumps(dict(worker=args.worker, pid=os.getpid(), host=host, t=time.time())).encode())
        os.close(fd)
        return True

    model = None
    start, times = time.strftime("%Y-%m-%dT%H:%M:%S%z"), []
    while True:
        for x in prompts:
            oid = str(x["object_id"])
            f = gen_dir / f"{oid}.json"
            if f.exists() or not claim(oid):
                continue
            if f.exists():                                               # finished between the check and the claim
                continue
            if model is None:
                G = make_guarded_class()
                model = G(BrickGPTConfig(model_name_or_path=args.model, use_gurobi=bool(args.use_gurobi),
                                         **SETTINGS[args.setting]),
                          guard_mode=args.guard_mode, guard_max_rejections=args.guard_max_rejections,
                          guard_max_rollbacks=args.guard_max_rollbacks)
                if args.log_events:
                    p = args.log_events.replace("{worker}", args.worker)
                    Path(p).parent.mkdir(parents=True, exist_ok=True)
                    model.enable_event_log(p, static=static_info(args))
                print(f"[{args.worker}] device={model.device} n={len(prompts)}", flush=True)
            seed = x.get("seed", args.seed)
            model._ev_meta = dict(uid=oid, seed=seed, worker=args.worker, category_id=x.get("category_id"),
                                  gt_n_bricks=gt_size(x), train_idx=x.get("train_idx"))
            transformers.set_seed(seed)
            t0 = time.time()
            y = model(x["caption"])
            dt = time.time() - t0
            row = x | {"output": y["bricks"].to_txt(), "rejection_reasons": dict(y["rejection_reasons"]),
                       "n_regenerations": y["n_regenerations"], "generation_time": dt}
            tmp = f.with_suffix(f".tmp.{args.worker}")
            json.dump(row, open(tmp, "w"))
            os.replace(tmp, f)
            times.append(dt)
            print(f"[{args.worker}] {oid} {dt:.1f}s bricks={len(y['bricks'])} done={len(times)}", flush=True)
        stale = []                                                       # claims of dead workers on this host
        for c in qd.glob("*.claim"):
            if (gen_dir / f"{c.stem}.json").exists():
                continue
            try:
                info = json.loads(c.read_text())
            except Exception:  # noqa: BLE001
                continue
            if info.get("host") == host and not alive(int(info.get("pid", -1))):
                stale.append(c)
        if not stale:
            break
        for c in stale:
            c.unlink(missing_ok=True)
    meta = dict(worker=args.worker, start_time=start, end_time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                new_builds=len(times), seconds_total_new=sum(times), n_selected=len(prompts), args=vars(args))
    json.dump(meta, open(Path(args.out) / f"run_meta_{args.worker}.json", "w"), indent=2)
    print("done:", meta, flush=True)


if __name__ == "__main__":
    main()
