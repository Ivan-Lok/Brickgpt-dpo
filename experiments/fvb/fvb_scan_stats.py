"""Per-batch stats for the FVB scan batches (AI-generated, Claude cloud Controller). usage: fvb_scan_stats.py <bNN> <wall_s>"""
import json, glob, collections, sys
b, wall = sys.argv[1], float(sys.argv[2])
out = dict(batch=b, wall_s=wall)
for t in ("chairs", "tables"):
    rows = []
    for f in glob.glob(f"harvest2/fvb_scan_{b}_{t}/samples_*.jsonl"):
        for l in open(f):
            try: rows.append(json.loads(l))
            except Exception: pass
    import os; q = f"fvb_scan/queue/fvb_scan_{b}_{t}.jsonl"; q = q if os.path.exists(q) else f"fvb_scan/fvb_scan_{b}_{t}.jsonl"
    try: d = dict(n_rows=sum(1 for _ in open(q)))
    except Exception: d = {}
    s = [r["seconds"] for r in rows]
    out[t] = dict(rows=d.get("n_rows"), kept=d.get("n_rows"), dropped=len(d.get("dropped", [])), floating=len(d.get("floating", [])),
                  samples=len(rows), stable_eos=sum(bool(r.get("stable_strict")) and r["eos"] for r in rows),
                  stop=dict(collections.Counter(r["stop_reason"] for r in rows)),
                  mean_s=round(sum(s) / len(s), 1) if s else None,
                  cuts_with_stable_eos=len({r["prefix_id"] for r in rows if r.get("stable_strict") and r["eos"]}))
json.dump(out, open(f"fvb_scan/{b}_sample_stats.json", "w"), indent=1)
print(json.dumps(out))
