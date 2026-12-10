#!/usr/bin/env python3
"""Render every build to a 512x512 PNG with the official BrickGPT renderer. (AI-generated, 2026-11-30; Ivan to review)

Same pipeline as AvaLovelace1/BrickGPT-experiments@7c3cce4 evaluate.py _render_bricks: BrickStructure.to_ldr() ->
brickgpt/render_bricks.py (Cycles on GPU, 512 samples, 512x512, fov 45; the installed brickgpt@9c53c7c has the same
settings as the experiments copy), one subprocess per image because bpy is not thread safe. Their code has no licence,
so nothing is copied here: the installed renderer is loaded at run time with one hook inserted before render(), which
records the effective settings and applies --samples (same value for every model; default: renderer's own).

Run on a box after `source ~/render_deps/render_env.sh`, from anywhere (paths are relative to the project root):
  python clip_eval/render_all.py --only gt --limit 3          # smoke test + timing
  python clip_eval/render_all.py                              # all default sources, 131 prompts each
  python clip_eval/render_all.py --add prefix_ep4=runs/guard_harvest/eval/prefix_ep4
  python clip_eval/render_all.py --dry-run                    # only write .ldr files (no bpy needed)
Existing PNGs are skipped, so it is resumable."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = "runs/final/data/eval_tablechair.json"
# model name -> eval run folder with generations/<object_id>.json; "gt" = ground-truth build of the eval row.
# Paths are the box layout. On the Mac: prefix_ep3=runs/sync_20261130/west/runs/guard_harvest/eval/prefix_ep3,
# armA=runs/guard_harvest/west/eval/sftsup_then_dpo_full131 (pass with --source).
SOURCES = {
    "gt": None,
    "sft": "runs/final/sft",
    "local_m5": "runs/final/local_m5",
    "prefix": "runs/final/prefix",
    "prefix_ep3": "runs/guard_harvest/eval/prefix_ep3",
    "armA": "runs/guard_harvest/eval/sftsup_then_dpo",
}
HOOK_CALL = "bpy.ops.render.render(write_still=True)"


def sources(args):
    src = dict(SOURCES)
    for spec in args.source + args.add:
        name, path = spec.split("=", 1)
        src[name] = path
    if args.only:
        src = {k: src[k] for k in args.only.split(",")}
    return src


def eval_rows(path, limit=None):
    rows = json.load(open(ROOT / path))
    return rows[:limit] if limit else rows


def build_text(model, folder, row):
    """The brick text of one build: the eval row's ground truth for "gt", else the run's generation (None if missing)."""
    if model == "gt":
        return next(m["content"] for m in row["messages"] if m["role"] == "assistant")
    f = ROOT / folder / "generations" / f"{row['object_id']}.json"
    return json.load(open(f))["output"] if f.exists() else None


def to_ldr(text):
    """(ldr string, None) or (None, reason)."""
    from brickgpt.data import BrickStructure
    try:
        bricks = BrickStructure.from_txt(text)
    except Exception as err:  # malformed model output
        return None, f"parse_error: {type(err).__name__}"
    if len(bricks) == 0:
        return None, "empty"
    try:
        return bricks.to_ldr(), None
    except ValueError as err:  # same case the official code skips
        return None, f"ldr_error: {err}"


# ---------------------------------------------------------------- worker: render one .ldr

def patched_renderer(samples, device=None, denoiser=None, times=None):
    origin = importlib.util.find_spec("brickgpt.render_bricks").origin
    code = Path(origin).read_text()
    if code.count(HOOK_CALL) != 1:
        sys.exit(f"{origin}: expected exactly one '{HOOK_CALL}'")
    module = types.ModuleType("render_bricks_hooked")
    module.__file__ = origin

    def pre_render(bpy):
        scene = bpy.context.scene
        prefs = bpy.context.preferences.addons["cycles"].preferences
        if device:                                    # e.g. OPTIX; default: the renderer's own (CUDA)
            prefs.compute_device_type = device
            prefs.get_devices()
            for d in prefs.devices:
                d.use = d.type == device
        if samples:
            scene.cycles.samples = samples
        if denoiser == "NONE":
            scene.cycles.use_denoising = False
        elif denoiser:                                # OPTIX or OPENIMAGEDENOISE
            scene.cycles.use_denoising = True
            scene.cycles.denoiser = denoiser
        gpus = sorted({d.name for d in prefs.devices if d.use}) if scene.cycles.device == "GPU" else []
        print(f"RENDER_INFO samples={scene.cycles.samples} adaptive={scene.cycles.use_adaptive_sampling} "
              f"denoise={scene.cycles.use_denoising}:{scene.cycles.denoiser} device={scene.cycles.device}/"
              f"{prefs.compute_device_type} gpus={gpus} bpy={bpy.app.version_string}", file=sys.stderr, flush=True)
        if times is not None:
            times["pre"] = time.time()

    module._pre_render = pre_render
    exec(compile(code.replace(HOOK_CALL, f"_pre_render(bpy); {HOOK_CALL}"), origin, "exec"), module.__dict__)
    return module


def worker(ldr, png, samples, device, denoiser):
    times = {"start": time.time()}
    renderer = patched_renderer(samples, device, denoiser, times)
    png = Path(png)
    part = png.with_name(png.stem + ".part.png")
    renderer.render_bricks(str(ldr), str(part), square_image=True, instructions_look=False)  # as the official main()
    os.replace(part, png)
    done = time.time()
    print(f"RENDER_TIMES load={times.get('pre', done) - times['start']:.1f} render={done - times.get('pre', done):.1f}",
          file=sys.stderr, flush=True)


# ---------------------------------------------------------------- driver

LOAD_RENDER = []  # (load seconds, render seconds) per rendered image


def versions():
    out = {}
    try:
        info = json.loads(importlib.metadata.distribution("brickgpt").read_text("direct_url.json"))
        out["brickgpt_commit"] = info.get("vcs_info", {}).get("commit_id")
    except Exception:
        out["brickgpt_commit"] = None
    spec = importlib.util.find_spec("ImportLDraw")
    if spec and spec.submodule_search_locations:
        r = subprocess.run(["git", "-C", list(spec.submodule_search_locations)[0], "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        out["importldraw_commit"] = r.stdout.strip() or None
        bg = Path(list(spec.submodule_search_locations)[0]) / "loadldraw" / "background.exr"
        out["background_exr_sha256"] = hashlib.sha256(bg.read_bytes()).hexdigest() if bg.exists() else None
    out["ldraw_library"] = os.environ.get("LDRAW_LIBRARY_PATH")
    return out


def render_one(task, extra, timeout):
    model, oid, ldr, png = task
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(ldr), str(png)]
    cmd += extra
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return model, oid, "failed: timeout", time.time() - t0, None
    info = next((ln for ln in r.stderr.splitlines() if ln.startswith("RENDER_INFO")), None)
    split = next((ln for ln in r.stderr.splitlines() if ln.startswith("RENDER_TIMES")), None)
    if split:
        LOAD_RENDER.append(tuple(float(x.split("=")[1]) for x in split.split()[1:3]))
    if r.returncode != 0 or not Path(png).exists():
        return model, oid, "failed: " + " | ".join(r.stderr.strip().splitlines()[-3:])[-400:], time.time() - t0, info
    return model, oid, "rendered", time.time() - t0, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=EVAL)
    ap.add_argument("--out", default="runs/clip_eval/renders")
    ap.add_argument("--source", action="append", default=[], help="name=dir, replaces a default source")
    ap.add_argument("--add", action="append", default=[], help="name=dir, adds a model")
    ap.add_argument("--only", help="comma-separated model names")
    ap.add_argument("--limit", type=int, help="first N prompts of the eval order")
    ap.add_argument("--samples", type=int, help="Cycles samples for every model (default: the renderer's, 512)")
    ap.add_argument("--device", choices=["CUDA", "OPTIX"], help="Cycles backend for every model (default: CUDA)")
    ap.add_argument("--denoiser", choices=["OPTIX", "OPENIMAGEDENOISE", "NONE"],
                    help="denoiser for every model (default: whatever the renderer sets)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel render subprocesses")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per image")
    ap.add_argument("--dry-run", action="store_true", help="write .ldr files only")
    ap.add_argument("--worker", nargs=2, metavar=("LDR", "PNG"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker[0], args.worker[1], args.samples, args.device, args.denoiser)
    extra = [x for flag, v in (("--samples", args.samples), ("--device", args.device), ("--denoiser", args.denoiser))
             if v for x in (flag, str(v))]

    out = ROOT / args.out
    rows, src = eval_rows(args.eval, args.limit), sources(args)
    status, tasks = {}, []
    for model, folder in src.items():
        if folder and not (ROOT / folder / "generations").is_dir():
            sys.exit(f"{model}: no generations folder under {ROOT / folder}")
        (out / model).mkdir(parents=True, exist_ok=True)
        for row in rows:
            oid = row["object_id"]
            text = build_text(model, folder, row)
            if text is None:
                status[(model, oid)] = "missing_generation"
                continue
            ldr_text, reason = to_ldr(text)
            if reason:
                status[(model, oid)] = reason
                continue
            ldr, png = out / model / f"{oid}.ldr", out / model / f"{oid}.png"
            if ldr.exists() and ldr.read_text() != ldr_text:
                sys.exit(f"{ldr} differs from this build (another source under the same name?): not overwriting")
            ldr.write_text(ldr_text)
            if png.exists():
                status[(model, oid)] = "exists"
            elif args.dry_run:
                status[(model, oid)] = "ldr_ok"
            else:
                tasks.append((model, oid, ldr, png))

    infos, seconds = Counter(), []
    if tasks:
        print(f"rendering {len(tasks)} images, {args.jobs} at a time")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for i, (model, oid, st, sec, info) in enumerate(
                    pool.map(lambda t: render_one(t, extra, args.timeout), tasks), 1):
                status[(model, oid)] = st
                if st == "rendered":
                    seconds.append(sec)
                else:
                    print(f"  {model}/{oid}: {st}", flush=True)
                if info:
                    infos[info.split(" ", 1)[1]] += 1
                    if i == 1:
                        print(" ", info, flush=True)
                        if "gpus=[]" in info:
                            print("  WARNING: no GPU selected, rendering on the CPU will be very slow", flush=True)
                if i % 25 == 0 or i == len(tasks):
                    mean = statistics.mean(seconds) if seconds else float("nan")
                    print(f"  {i}/{len(tasks)} done, {mean:.1f} s/image per job", flush=True)

    summary = {m: dict(Counter(st.split(":")[0] for (mm, _), st in status.items() if mm == m)) for m in src}
    for model, counts in summary.items():
        print(f"{model}: {counts}")
    meta_path = out / "render_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
    meta["runs"].append({
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "argv": sys.argv[1:], "sources": src,
        "samples_arg": args.samples, "device_arg": args.device, "denoiser_arg": args.denoiser, "render_info": dict(infos), "counts": summary,
        "load_render_seconds_mean": [statistics.mean(x) for x in zip(*LOAD_RENDER)] if LOAD_RENDER else None,
        "seconds_per_image": {"n": len(seconds), "mean": statistics.mean(seconds) if seconds else None,
                              "median": statistics.median(seconds) if seconds else None},
        "problems": {f"{m}/{o}": s for (m, o), s in status.items() if s.split(":")[0] not in ("rendered", "exists", "ldr_ok")},
        **versions()})
    meta_path.write_text(json.dumps(meta, indent=1))
    sys.exit(1 if any(s.startswith("failed") for s in status.values()) else 0)


if __name__ == "__main__":
    main()
