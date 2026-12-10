"""per_sample.jsonl (eval order, full brick text) from run_baseline's generations/. AI-generated; see AI_USE_LOG.md.
Usage: python make_per_sample.py --run runs/final/sft --eval runs/final/data/eval_tablechair.json"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--eval", required=True)
args = ap.parse_args()
ev = json.load(open(args.eval))
rows, missing = [], 0
for x in ev:
    f = Path(args.run) / "generations" / f"{x['object_id']}.json"
    if not f.exists():
        missing += 1
        continue
    g = json.load(open(f))
    rows.append(dict(object_id=g["object_id"], category_id=g.get("category_id"), caption=g["caption"], output=g["output"],
                     n_bricks=len([ln for ln in g["output"].split("\n") if ln.strip()]), generation_time=g["generation_time"],
                     n_regenerations=g.get("n_regenerations"), rejection_reasons=g.get("rejection_reasons")))
with open(Path(args.run) / "per_sample.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"{args.run}: {len(rows)} rows, {missing} missing")
