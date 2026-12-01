"""Build scan inputs from prefixes dropped by the FVB prefix check (AI-generated, Claude cloud Controller, 2026-12-01).
usage: fvb_scan_prep.py <bNN> <out.jsonl>  (run in ~/brickgpt-project; West samples synced to fvb_scan/west_h2ep2/)"""
import json, sys, glob
b, out = sys.argv[1], sys.argv[2]
want = {}
for t in ("chairs", "tables"):
    try: d = json.load(open(f"fvb_full/{b}_{t}_dropped.json"))
    except FileNotFoundError: continue
    drop = set(d["dropped"]) | set(d.get("floating", []))
    for l in open(f"fvb_full/inbox/fvb_full_{b}_{t}.jsonl"):
        r = json.loads(l)
        if r["prefix_id"] in drop: want[r["source_sample"]] = r
found = {}
for f in glob.glob("harvest2/h2ep2/samples_*.jsonl") + glob.glob("fvb_scan/west_h2ep2/samples_*.jsonl"):
    for l in open(f):
        try: s = json.loads(l)
        except Exception: continue
        if s.get("sample_id") in want and s.get("prefix_len", 0) == 0: found[s["sample_id"]] = s
with open(out, "w") as o:
    for sid, r in want.items():
        if sid not in found: continue
        s = found[sid]
        o.write(json.dumps(dict(sample_id=sid, prefix_id=s["prefix_id"], source_prefix_id=s["prefix_id"], j=s["j"],
            caption=r["caption"], category=r["category"], uid=r["uid"], n_bricks=s["n_bricks"], build_txt=s["continuation_txt"],
            gt_n=r["gt_n"], gt_height=r["gt_height"], scan_source="dropped_prefix", dropped_prefix_id=r["prefix_id"])) + "\n")
print(f"{b}: dropped sources wanted {len(want)}, found {len(found)}, missing {sorted(set(want) - set(found))}")
