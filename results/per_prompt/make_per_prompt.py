"""Per-prompt table for poster: one row per caption x model (dev131 + devcat). Uses poster/code/score_builds.py metrics.
Run from repo root: python3 results/per_prompt/make_per_prompt.py <path to poster/code> <path to poster/data>"""
import sys, json, csv, os
sys.path.insert(0, sys.argv[1]); import score_builds as SB
D = sys.argv[2]; R = "results"
cats = {x["object_id"]: x["category_name"] for x in map(json.loads, open(f"{D}/devcat.jsonl"))}
runs = {"dev131": {"sft": f"{R}/dev131_dec2/sft", "ep2": f"{R}/dev131_dec2/ep2", "ep4": f"{R}/dev131_dec2/ep4",
                   "ld36": f"{R}/dev131_dec2/ld36", "ld72": f"{R}/dev131_dec2/ld72"},
        "devcat": {"sft": f"{R}/devcat_dec2/sft", "ld36": f"{R}/devcat_dec2/ld36", "ld72": f"{R}/devcat_dec2/ld72",
                   "m1": f"{R}/devcat_dec2/m1", "m2": f"{R}/devcat_dec2/m2", "m2_72": f"{R}/devcat_dec2/m2_72"}}
prom = {"dev131": f"{D}/dev131_eval.json", "devcat": f"{D}/devcat_eval.json"}
cols = ["set", "model", "object_id", "category", "caption", "stable_tol0", "stable_tol1e-6", "dense", "floating",
        "n_bricks", "gt_n_bricks", "height", "gt_height", "fill", "gt_fill"]
out = []
for ds, arms in runs.items():
    for m, d in arms.items():
        for r in SB.score(d, prom[ds]):
            cat = cats.get(r["object_id"]) or {"03001627": "chair", "04379243": "table"}.get(r["category_id"], "")
            out.append([ds, m, r["object_id"], cat, r["caption"], int(r["stable@0"]), int(r["stable@1e-06"]), int(r["dense"]),
                        int(r["floating"]), r["n"], r["gt_n"], r["height"], r["gt_height"], round(r["fill"], 3), round(r["gt_fill"], 3)])
with open(f"{R}/per_prompt/per_prompt_all_models.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols); w.writerows(out)
with open(f"{R}/per_prompt/per_prompt_ld72.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols); w.writerows([r for r in out if r[1] == "ld72"])
print(len(out), "rows")
