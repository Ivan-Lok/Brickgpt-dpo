"""CLIPScore for every best-of-N sample (AI-generated, Claude, 2026-11-30; see AI_USE_LOG.md).

  prep:  python bon/bon_clip.py prep  --tag ep2      -> bon/<tag>/clipsrc/{rows.json,gt_rows.json,generations/}
  score: python bon/bon_clip.py score --tag ep2      -> bon/<tag>/clip.jsonl (sample_id, clip) + gt_clip.jsonl (uid, clip)
Rendering in between = clip_eval/render_all.py with the same fast settings as the 131-prompt CLIP eval
(Cycles CUDA, 64 samples, OIDN); see bon/bon_clip.sh. CLIPScore definition = clip_eval/metrics.py (ViT-B/32,
"A LEGO model of: <caption>", max(cos, 0)). Only Gurobi-stable samples are rendered (set BON_CLIP_ALL=1 for all); unstable builds stay renderable later from samples_*.jsonl.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "score"])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    D = ROOT / "bon" / args.tag
    C = D / "clipsrc"
    pool = {json.loads(l)["prefix_id"]: json.loads(l) for l in open(ROOT / "bon/prefix_pool.jsonl")}
    if args.mode == "prep":
        (C / "generations").mkdir(parents=True, exist_ok=True)
        (C / "gt" / "generations").mkdir(parents=True, exist_ok=True)
        rows, gts = [], {}
        for f in sorted(glob.glob(str(D / "samples_*.jsonl"))):
            for l in open(f):
                try:
                    s = json.loads(l)
                except Exception:  # noqa: BLE001
                    continue
                if not s.get("stable_strict") and not os.environ.get("BON_CLIP_ALL"):
                    continue    # Planner review: only stable samples can be chosen / C / F rejected; S and L need no CLIP
                p = pool[s["prefix_id"]]
                g = C / "generations" / f"{s['sample_id']}.json"
                if not g.exists():
                    json.dump(dict(output=p["prefix_txt"] + s["continuation_txt"]), open(g, "w"))
                rows.append(dict(object_id=s["sample_id"], caption=p["caption"],
                                 messages=[dict(role="assistant", content=p["gt_bricks"])]))
                gts[p["uid"]] = dict(object_id=p["uid"], caption=p["caption"],
                                     messages=[dict(role="assistant", content=p["gt_bricks"])])
        json.dump(rows, open(C / "rows.json", "w"))
        json.dump(list(gts.values()), open(C / "gt_rows.json", "w"))
        print(f"prep: {len(rows)} samples, {len(gts)} GT captions")
        return
    sys.path.insert(0, str(ROOT / "clip_eval"))
    from metrics import RealEmbedder
    emb = RealEmbedder()
    png = lambda d, oid: str(D / "renders" / d / f"{oid}.png")  # noqa: E731
    gt_rows = json.load(open(C / "gt_rows.json"))
    gh = [r for r in gt_rows if os.path.exists(png("gt", r["object_id"]))]
    gsc = emb.clipscore([png("gt", r["object_id"]) for r in gh], [r["caption"] for r in gh])
    with open(D / "gt_clip.jsonl", "w") as f:
        for r, v in zip(gh, gsc):
            f.write(json.dumps({"uid": r["object_id"], "clip": round(float(v), 5)}) + "\n")
    print(f"gt: {len(gh)}/{len(gt_rows)} scored")
    have_gt = {r["object_id"] for r in gh}
    rows = json.load(open(C / "rows.json"))
    sid2uid = {}
    for f in glob.glob(str(D / "samples_*.jsonl")):
        for l in open(f):
            try:
                s = json.loads(l)
            except Exception:  # noqa: BLE001
                continue
            sid2uid[s["sample_id"]] = s["uid"]
    have = [r for r in rows if os.path.exists(png("bon", r["object_id"]))]
    P = [png("bon", r["object_id"]) for r in have]
    res = {"clip": emb.clipscore(P, [r["caption"] for r in have])}
    ok = [i for i, r in enumerate(have) if sid2uid.get(r["object_id"]) in have_gt]
    for kind, nm in (("dino", "dino_vs_gt"), ("clip_img", "clip_img_vs_gt")):
        v = [None] * len(have)
        for k in range(0, len(ok), 256):   # chunks keep memory small
            idx = ok[k:k + 256]
            sim = emb.similarity(kind, [P[i] for i in idx], [png("gt", sid2uid[have[i]["object_id"]]) for i in idx])
            for i, x in zip(idx, sim):
                v[i] = round(float(x), 5)
        res[nm] = v
    with open(D / "clip.jsonl", "w") as f:
        for i, r in enumerate(have):
            f.write(json.dumps({"sample_id": r["object_id"], "clip": round(float(res["clip"][i]), 5),
                                "dino_vs_gt": res["dino_vs_gt"][i], "clip_img_vs_gt": res["clip_img_vs_gt"][i]}) + "\n")
    print(f"samples: {len(have)}/{len(rows)} scored -> {D / 'clip.jsonl'}")


if __name__ == "__main__":
    main()
