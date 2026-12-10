"""CPU tests for clip_eval (no model downloads, no bpy). (AI-generated, 2026-11-30)
usage (project root): python clip_eval/test_clip_eval.py [--source name=dir ...] [--tmp DIR]"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics  # noqa: E402
import render_all  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--source", action="append", default=[])
ap.add_argument("--tmp")
args = ap.parse_args()
tmp = Path(args.tmp or tempfile.mkdtemp(prefix="clip_eval_test_"))
src_args = [x for s in args.source for x in ("--source", s)]


def check(cond, msg):
    if not cond:
        sys.exit(f"FAIL: {msg}")
    print(f"ok: {msg}")


# 1. formulas and statistics
e = metrics.MockEmbedder()
check(min(e.clipscore(["a", "b", "c"], ["x", "y", "z"])) >= 0, "clip score is clipped at 0")
check(abs(e.similarity("dino", ["k"], ["k"])[0] - 1) < 1e-12, "identical features give similarity (1+1)/2 = 1")
check(metrics.boot_ci([0.25] * 9, 500, 0) == [0.25, 0.25], "bootstrap CI of a constant is the constant")


def row(n, gt, v):
    return {"n_bricks": n, "gt_bricks": gt, "clip": v, "dino_vs_gt": v, "clip_img_vs_gt": v}


t = {}
for i, (n_m, n_ref) in enumerate([(100, 90), (160, 90), (230, 90), (90, 400)]):   # gt 100: m long on #1 (1.5x), #2 (2x)
    t[("prefix", str(i))] = row(n_ref, 100, 0.5 + i / 100)
    t[("m", str(i))] = row(n_m, 100, 0.6 + i / 100)
s = metrics.summarize(t, ["prefix", "m"], "prefix", n_boot=200)
check([s[k]["m"]["captions_in_subset"] for k in ("all", ">1.5x GT", ">2x GT")] == [4, 2, 1],
      "long subsets use the model's own length vs GT (not the reference's)")
check(all(abs(s[k]["m"]["clip_minus_prefix"]["mean"] - 0.1) < 1e-9 for k in s), "paired diff is per caption")

# 2. render_all dry run (real to_ldr on every build)
r = subprocess.run([sys.executable, str(HERE / "render_all.py"), "--dry-run", "--out", str(tmp / "renders"), *src_args],
                   capture_output=True, text=True)
print(r.stdout.strip())
check(r.returncode == 0, f"render_all --dry-run exits 0 ({r.stderr.strip()[-300:]})")
meta = json.loads((tmp / "renders" / "render_meta.json").read_text())["runs"][-1]
n_ldr = len(list((tmp / "renders").glob("*/*.ldr")))
check(n_ldr == sum(c.get("ldr_ok", 0) for c in meta["counts"].values()), f"{n_ldr} .ldr files written, as counted")

# 3. metrics end to end with mock features, plus a copy of the reference to test pairing
names = list(render_all.SOURCES) + ["prefix_copy"]
out = metrics.main(["--mock", "--out", str(tmp / "results"), "--add", "prefix_copy=runs/final/prefix",
                    "--bootstrap", "300", *src_args])
rows = list(csv.DictReader(open(out / "per_caption.csv")))
check(list(rows[0]) == ["model", "object_id", "n_bricks", "gt_bricks", "stable", "clip", "dino_vs_gt",
                        "clip_img_vs_gt"], "per_caption.csv columns")
check(len(rows) == 131 * len(names), f"{len(rows)} rows = 131 captions x {len(names)} models")
check(all(r_["dino_vs_gt"] == "" and r_["clip_img_vs_gt"] == "" for r_ in rows if r_["model"] == "gt"),
      "no GT-vs-GT image similarity")
summ = json.loads((out / "summary.json").read_text())
copy = summ["summary"]["all"]["prefix_copy"]
check(all(copy[f"{m}_minus_prefix"]["mean"] == 0.0 for m in metrics.METRICS), "identical builds give paired diff 0")
src = render_all.sources(argparse.Namespace(source=args.source, add=[], only=None))
for name, folder in src.items():
    if name == "gt":
        continue
    recs = json.load(open(render_all.ROOT / folder / "failures.json"))["builds"]
    want = sum(x["n_bricks"] > 2 * x["gt_bricks"] for x in recs)
    got = summ["summary"][">2x GT"][name]["captions_in_subset"]
    check(got == want, f"{name}: >2x GT subset has {got} captions, matching failures.json ({want})")
    mism = sum(int(r_["n_bricks"]) != x["n_bricks"] for x in recs for r_ in rows
               if r_["model"] == name and r_["object_id"] == x["object_id"] and r_["n_bricks"] != "")
    check(mism == 0, f"{name}: n_bricks match failures.json")
    check(all(r_["stable"] in ("0", "1") for r_ in rows if r_["model"] == name), f"{name}: stable filled")
pb = [json.loads(x) for x in open(out / "per_build.jsonl")]
keys = ["object_id", "model", "clip_text", "clip_img_vs_gt", "dino_vs_gt", "stable@0", "n_bricks", "gt_bricks", "excluded"]
check(len(pb) == len(rows) and all(list(p) == keys for p in pb), "per_build.jsonl: one line per build, expected fields")
gtl = [p for p in pb if p["model"] == "GT"]
check(len(gtl) == 131 and all(p["clip_text"] is not None or p["excluded"] for p in gtl)
      and all(p["stable@0"] is None and p["dino_vs_gt"] is None for p in gtl),
      "per_build.jsonl: 131 GT lines scored against their own captions")
check(all((p["excluded"] is None) == (p["clip_text"] is not None) for p in pb), "only excluded builds have null CLIP")
scored = {(("GT" if r_["model"] == "gt" else r_["model"]), r_["object_id"]): r_["clip"] for r_ in rows}
check(all((scored[(p["model"], p["object_id"])] == "") == (p["clip_text"] is None) for p in pb)
      and all(isinstance(p["stable@0"], bool) for p in pb if p["model"] != "GT"),
      "per_build.jsonl agrees with per_caption.csv and has stable@0 for every model build")
print("excluded:", summ["meta"]["excluded"])
print("ALL TESTS PASSED, outputs in", tmp)
