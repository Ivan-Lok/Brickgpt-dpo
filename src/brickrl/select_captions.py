"""Pick N training captions, one per object, stratified over categories, excluding test objects.
(AI-generated boilerplate; see AI_USE_LOG.md)

Usage: python -m brickrl.select_captions --n 2000 --out data/captions_2000.jsonl --seed 0

NOTE: column names below (object_id, category_id, captions, bricks) are what we expect from
StableText2Brick. Run once and check `ds.column_names`; fix COLS if they differ.
"""
import argparse
import random
from collections import defaultdict

from datasets import load_dataset

from .io_utils import write_jsonl

DATASET = "AvaLovelace/StableText2Brick"
COLS = dict(obj="object_id", cat="category_id", captions="captions", bricks="bricks")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--revision", default=None, help="pin the HF dataset revision you cite")
    args = ap.parse_args()

    ds = load_dataset(DATASET, revision=args.revision)
    print("columns:", ds["train"].column_names)
    missing = [c for c in COLS.values() if c not in ds["train"].column_names]
    if missing:
        raise SystemExit(f"Columns {missing} not found; edit COLS in select_captions.py")

    test_objs = set(ds["test"][COLS["obj"]])
    rng = random.Random(args.seed)

    # one structure per object, grouped by category
    by_cat = defaultdict(dict)
    for i, row in enumerate(ds["train"]):
        if row[COLS["obj"]] in test_objs:
            continue
        by_cat[row[COLS["cat"]]].setdefault(row[COLS["obj"]], i)

    cats = sorted(by_cat)
    per_cat = max(1, args.n // len(cats))
    rows = []
    for c in cats:
        objs = list(by_cat[c].items())
        rng.shuffle(objs)
        for obj, idx in objs[:per_cat]:
            r = ds["train"][idx]
            rows.append({
                "uid": f"{obj}",
                "train_idx": idx,
                "category": c,
                "caption": rng.choice(r[COLS["captions"]]),
                "gt_bricks": r[COLS["bricks"]],   # needed later for the IoU shape filter
            })
    rng.shuffle(rows)
    rows = rows[: args.n]
    write_jsonl(args.out, rows)
    print(f"wrote {len(rows)} captions over {len(cats)} categories -> {args.out}")


if __name__ == "__main__":
    main()
