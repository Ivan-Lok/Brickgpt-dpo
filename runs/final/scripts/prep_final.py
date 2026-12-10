"""Final run inputs (coordinator brief 2026-11-28 23:32 UTC, Ivan's go). AI-generated; see AI_USE_LOG.md.
- Training pairs: ALL pilot+tc pairs from data/pairs_tc (local_m5 / prefix / seq), minus pairs with chosen == rejected.
- Shuffled-label control: local_m5 with chosen/rejected swapped on a random 50% (seed 42).
- Eval prompts: the table (04379243) + chair (03001627) rows of data/eval_dataset.json (expected n = 131).
Usage (project root): python runs/final/scripts/prep_final.py --out_dir runs/final/data
"""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_dir", default="data/pairs_tc")
    ap.add_argument("--eval", default="data/eval_dataset.json")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    for fmt in ("local_m5", "prefix", "seq"):
        rows = [json.loads(ln) for ln in open(f"{args.pairs_dir}/pairs_{fmt}.jsonl") if ln.strip()]
        keep = [r for r in rows if r["chosen_txt"] != r["rejected_txt"]]
        with open(out / f"train_{fmt}.jsonl", "w") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        info[fmt] = dict(pairs=len(rows), kept=len(keep), dropped_identical=len(rows) - len(keep),
                         mean_n_w=sum(r["n_w"] for r in keep) / len(keep), mean_n_l=sum(r["n_l"] for r in keep) / len(keep))
        if fmt == "local_m5":
            swap = set(random.Random(args.seed).sample(range(len(keep)), len(keep) // 2))
            with open(out / "train_local_m5_shuffled.jsonl", "w") as f:
                for i, p in enumerate(keep):
                    q = dict(p)
                    if i in swap:
                        q.update(chosen_txt=p["rejected_txt"], rejected_txt=p["chosen_txt"], chosen_eos=p["rejected_eos"],
                                 rejected_eos=p["chosen_eos"], n_w=p["n_l"], n_l=p["n_w"], label_swapped=True)
                    f.write(json.dumps(q) + "\n")
            info["shuffled"] = dict(kept=len(keep), swapped=len(swap))
    ev = json.load(open(args.eval))
    tc = [x for x in ev if str(x.get("category_id")) in ("04379243", "03001627")]
    json.dump(tc, open(out / "eval_tablechair.json", "w"))
    info["eval"] = dict(total=len(ev), tablechair=len(tc), table=sum(str(x["category_id"]) == "04379243" for x in tc),
                        chair=sum(str(x["category_id"]) == "03001627" for x in tc))
    assert len(tc) == 131, f"expected 131 table+chair eval prompts, got {len(tc)}"
    json.dump(info, open(out / "prep_summary.json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
